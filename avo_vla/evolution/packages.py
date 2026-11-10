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

"""Content-addressed multi-file candidates and mutable, run-local workspaces."""
import hashlib
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path, PurePosixPath

MAX_BYTES = 1_000_000

def safe_name(name):
    if not isinstance(name, str):
        raise ValueError("Workspace path must be text")
    p = PurePosixPath(name)
    if name != str(p) or p.is_absolute() or '..' in p.parts or not p.parts or '\\' in name:
        raise ValueError('Use a relative workspace path without traversal')
    if any(part.startswith('.') for part in p.parts) or p.suffix not in {'.py', '.md', '.json', '.txt'}:
        raise ValueError('Only Python, Markdown, JSON and text workspace files are supported')
    if p.parts[0] in {'bundle.json', 'candidate.json'}:
        raise ValueError('Package metadata is managed by the harness')
    return str(p)

def validate_files(files, entrypoint='tracker.py'):
    if not isinstance(files, dict) or not files or len(files) > 64:
        raise ValueError('A package contains 1..64 files')
    if safe_name(entrypoint) not in files or not entrypoint.endswith('.py'):
        raise ValueError('Package entrypoint must be a supplied Python file')
    for name, content in files.items():
        safe_name(name)
        if not isinstance(content, str):
            raise ValueError('Workspace files must be text')
    if sum(len(v.encode()) for v in files.values()) > MAX_BYTES:
        raise ValueError('Package exceeds 1 MB')

def package_hash(files, entrypoint='tracker.py'):
    validate_files(files, entrypoint)
    return hashlib.sha256(json.dumps({'entrypoint': entrypoint, 'files': files}, sort_keys=True).encode()).hexdigest()

def write_package(directory, files, entrypoint='tracker.py'):
    from avo_vla.evolution.experiment_store import atomic_json
    validate_files(files, entrypoint)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    atomic_json(root / 'bundle.json', {'entrypoint': entrypoint, 'files': sorted(files),
                                      'package_hash': package_hash(files, entrypoint)})
    return root / entrypoint

def read_package(entry):
    entry = Path(entry).resolve()
    root = entry if entry.is_dir() else entry.parent
    # Nested entrypoints locate the closest package descriptor.
    if not (root / 'bundle.json').exists() and entry.is_file():
        for parent in entry.parents:
            if (parent / 'bundle.json').exists():
                root = parent
                break
    descriptor = root / 'bundle.json'
    if not descriptor.exists():
        return {entry.name: entry.read_text()}, entry.name, entry.parent
    meta = json.loads(descriptor.read_text())
    files = {}
    for name in meta['files']:
        name = safe_name(name)
        p = root / name
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            raise ValueError('Package contains an external path')
        files[name] = p.read_text()
    if package_hash(files, meta['entrypoint']) != meta['package_hash']:
        raise ValueError('Candidate package changed after freezing')
    return files, meta['entrypoint'], root

def module_hash(entry):
    files, main, root = read_package(entry)
    if (root / 'bundle.json').exists():
        return package_hash(files, main)
    return hashlib.sha256(files[main].encode()).hexdigest()

def load_module(entry):
    """Unique package namespace prevents helper-module reuse between candidates."""
    files, main, root = read_package(entry)
    namespace = 'avo_candidate_' + module_hash(entry)[:24]
    sys.dont_write_bytecode = True
    for key in list(sys.modules):
        if key == namespace or key.startswith(namespace + '.'):
            del sys.modules[key]
    pkg = types.ModuleType(namespace)
    pkg.__path__ = [str(root)]
    sys.modules[namespace] = pkg
    target = Path(entry).resolve()
    if target.is_file() and target.relative_to(root).as_posix() in files:
        main = target.relative_to(root).as_posix()
    dotted = main.removesuffix('.py').replace('/', '.')
    spec = importlib.util.spec_from_file_location(namespace + '.' + dotted, root / main)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    # No bytecode loading of entry; helper bytecode is disabled in worker/CLI.
    exec(compile(files[main], str(root / main), 'exec'), mod.__dict__)
    return mod

class CandidateWorkspace:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def files(self):
        result = {}
        for p in self.root.rglob('*'):
            if p.is_symlink():
                raise ValueError('Workspace symlinks are not allowed')
            if p.is_file() and '__pycache__' not in p.parts:
                name = safe_name(p.relative_to(self.root).as_posix())
                result[name] = p.read_text()
        return result

    def write(self, name, content):
        name = safe_name(name)
        files = self.files()
        files[name] = content
        # Partial workspaces may not yet have a tracker.
        if not isinstance(content, str) or len(files) > 64 or sum(len(v.encode()) for v in files.values()) > MAX_BYTES:
            raise ValueError('Workspace size limit exceeded')
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return {'path': name, 'bytes': len(content.encode())}

    def checkout(self, files):
        for p in self.root.iterdir():
            if p.is_dir(): shutil.rmtree(p)
            else: p.unlink()
        for name, content in files.items():
            self.write(name, content)
