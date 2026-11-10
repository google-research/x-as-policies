# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Separate candidate process with JSON RPC, bounded hooks and restricted OS I/O.

The AST gate plus OS audit restrictions reduce accidental escape; this is not a
replacement for container isolation against hostile native-extension exploits.
"""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import redirect_stdout
import numpy as np
from avo_vla.modules.base_tracker import ExecutionAction
from avo_vla.harness.contracts import InfrastructureError, ToolInputError
from avo_vla.evolution.execution_limits import deadline

# Perception methods a tracker may call on vision_tool: the VLM tools (ExperimentVision) and the
# offline FM tools (avo_vla/tools/fm_tools.FMVision). A call reaches the runner's vision object only
# if that object defines the method; otherwise the tracker gets "unavailable".
VLM_TOOLS = frozenset({'inspect', 'locate', 'locate_all', 'track_swap', 'verify'})
FM_TOOLS = frozenset({'detect', 'track'})
# e5 TPerc: 3D scene graph and demo-video analysis built on the FM server (avo_vla/tools/perc3d.py).
PERC3D_TOOLS = frozenset({'get_scene_graph', 'analyze_demo_video'})
VISION_TOOLS = VLM_TOOLS | FM_TOOLS | PERC3D_TOOLS


def _allowed_vision_tools():
    extra_raw = os.environ.get("XHARNESS_EXTRA_TOOLS")
    extra = frozenset(filter(None, extra_raw.split(","))) if extra_raw else frozenset()
    mod = sys.modules.get("x_harness.core.tools")
    if mod is not None:
        return VISION_TOOLS | mod.get_registered_tool_names() | extra
    return VISION_TOOLS | extra


def encode(value):
    from dataclasses import asdict, is_dataclass
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        value = value.numpy()
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject: raise ValueError('Object arrays are not allowed in candidate RPC')
        return {'__array__': base64.b64encode(value.tobytes()).decode(), 'dtype': str(value.dtype), 'shape': value.shape}
    if isinstance(value, np.generic): return value.item()
    if is_dataclass(value): return encode(asdict(value))
    if isinstance(value, dict): return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [encode(v) for v in value]
    return value


def decode(value):
    if isinstance(value, dict):
        if '__array__' in value:
            dtype = np.dtype(value['dtype'])
            if dtype.hasobject: raise ValueError('Object array RPC is forbidden')
            return np.frombuffer(base64.b64decode(value['__array__']), dtype=dtype).reshape(value['shape']).copy()
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list): return [decode(v) for v in value]
    return value


def restrict_io(package_root):
    """Deny network/process calls and file access outside code/runtime dependencies."""
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    # Data is passed via RPC: no demonstration/test files or credentials mounted as readable inputs.
    package_root = Path(package_root).resolve()
    descriptor = package_root / 'bundle.json'
    names = json.loads(descriptor.read_text())['files'] if descriptor.exists() else [p.name for p in package_root.glob('*.py')]
    allowed_files = {(package_root / name).resolve() for name in names} | {descriptor}
    # In a venv the standard library lives under sys.base_prefix, not sys.prefix; without it a stdlib
    # module not already loaded (statistics, heapq, string) fails to import.
    roots = [Path(sys.prefix).resolve(), Path(__file__).resolve().parents[1] / 'modules',
             Path(__file__).resolve().parents[1] / 'knowledge',
             *{Path(sysconfig.get_paths()[k]).resolve() for k in ('stdlib', 'platstdlib')}]
    def audit(event, args):
        if event == 'open' and not isinstance(args[0], int):
            path = Path(os.fsdecode(args[0])).resolve()
            mode, flags = args[1], args[2]
            if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)):
                raise PermissionError('Candidate file writes are forbidden')
            if path not in allowed_files and not any(path.is_relative_to(root) for root in roots):
                raise PermissionError('Candidate file read outside package/runtime dependencies')
        if event.startswith(('socket.', 'subprocess.', 'os.exec', 'os.spawn', 'os.fork')) or event in {
                'os.system', 'os.remove', 'os.rename', 'os.rmdir', 'os.mkdir', 'os.link', 'os.symlink', 'os.chmod', 'os.truncate'}:
            raise PermissionError('Candidate external I/O is forbidden')
    sys.addaudithook(audit)


class CandidateProcess:
    def __init__(self, entry, vision=None, task_name='', policy_seed=7):
        self.vision = vision
        project = Path(__file__).resolve().parents[2]
        self.stderr = tempfile.TemporaryFile(mode="w+t")
        self.process = subprocess.Popen([sys.executable, '-u', '-m', 'avo_vla.evolution.candidate_worker', str(Path(entry).resolve()), task_name, str(policy_seed)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True, cwd=project,
            env={'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': str(project), 'PYTHONDONTWRITEBYTECODE': '1',
                 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'XHARNESS_EXTRA_TOOLS': ','.join(sorted(_allowed_vision_tools()))})
        self.class_name = self._rpc('ready')["class_name"]

    def _rpc(self, method, *args, **kwargs):
        kwargs.pop('vision_tool', None)
        try:
            with deadline(150):
                try:
                    payload = json.dumps(encode({'method': method, 'args': args, 'kwargs': kwargs}))
                except (TypeError, ValueError, RuntimeError) as exc:
                    raise InfrastructureError(f'Candidate RPC input serialization failed: {exc}') from exc
                self.process.stdin.write(payload + '\n')
                self.process.stdin.flush()
                while True:
                    line = self.process.stdout.readline()
                    if not line:
                        self.stderr.seek(0)
                        raise ValueError('Candidate worker exited: ' + self.stderr.read()[-2000:])
                    message = decode(json.loads(line))
                    if message.get('vision'):
                        if not self.vision or message['vision'] not in _allowed_vision_tools() or not hasattr(self.vision, message['vision']):
                            reply = {'error': 'Requested perception tool is unavailable'}
                        else:
                            # Provider/infrastructure failures must propagate to the trusted runner;
                            # invalid input is the tracker's own error and is raised inside it.
                            try:
                                reply = {'result': getattr(self.vision, message['vision'])(*message['args'], **message['kwargs'])}
                            except ToolInputError as exc:
                                reply = {'error': str(exc)}
                        self.process.stdin.write(json.dumps(encode(reply)) + '\n'); self.process.stdin.flush()
                        continue
                    if 'error' in message: raise ValueError(message['error'])
                    return message.get('result')
        except BaseException:
            self.close()
            raise

    def set_task(self, *args, **kwargs): return self._rpc('set_task', *args, **kwargs)
    def get_action(self): return ExecutionAction(**self._rpc('get_action'))
    def get_context_summary(self): return self._rpc('get_context_summary')
    def update_step(self, *args, **kwargs): return self._rpc('update_step', *args, **kwargs)
    def should_verify_step(self): return self._rpc('should_verify_step')
    # e6 R2-Online-PDDL: the trusted controller's channel to avo_vla/representations/pddl_online_tracker.py.
    def online_hook(self, request): return self._rpc('online_hook', request)
    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout, self.stderr): stream.close()


def main():
    import inspect
    from avo_vla.evolution.packages import load_module, read_package
    entry = Path(sys.argv[1]); _, _, root = read_package(entry)
    # Load trusted interface dependencies before restricting untrusted runtime.
    import avo_vla.modules.state_machine  # noqa: F401
    np.random.seed(int(sys.argv[3]))
    restrict_io(root)
    rpc_output = sys.stdout
    class VisionProxy:
        def __getattr__(self, name):
            if name not in _allowed_vision_tools(): raise AttributeError(name)
            def call(*args, **kwargs):
                print(json.dumps(encode({'vision': name, 'args': args, 'kwargs': kwargs})), file=rpc_output, flush=True)
                reply = decode(json.loads(sys.stdin.readline()))
                if 'error' in reply: raise ValueError(reply['error'])
                return reply['result']
            return call
    with deadline(15), redirect_stdout(sys.stderr):
        module = load_module(entry)
        cls = getattr(module, 'WorkingMemoryTracker', None) or getattr(module, 'SpatialTracker', None)
        tracker = cls(**({'task_family': sys.argv[2]} if 'task_family' in inspect.signature(cls).parameters else {}))
    for line in sys.stdin:
        try:
            request = decode(json.loads(line)); method = request['method']
            if method == 'ready': result = {'class_name': cls.__name__}
            elif method == 'should_verify_step' and not hasattr(tracker, method): result = True
            else:
                if method not in {'set_task', 'get_action', 'get_context_summary', 'update_step', 'should_verify_step', 'online_hook'}:
                    raise ValueError('Unknown candidate method')
                fn = getattr(tracker, method); kwargs = request['kwargs']
                if method in {'set_task', 'update_step'}: kwargs['vision_tool'] = VisionProxy()
                params = inspect.signature(fn).parameters
                if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
                    kwargs = {k: v for k, v in kwargs.items() if k in params}
                with deadline(150), redirect_stdout(sys.stderr): result = fn(*request['args'], **kwargs)
            print(json.dumps(encode({'result': result})), flush=True)
        except Exception as exc:
            print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}), flush=True)

if __name__ == '__main__': main()
