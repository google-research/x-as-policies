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

"""Read-only, manifest-scoped expert demonstrations; never inferred from test data."""
import hashlib
import json
from pathlib import Path

class DemonstrationCatalog:
    def __init__(self, manifest, task):
        self.path = Path(manifest).resolve()
        self.task = task
        self.document = json.loads(self.path.read_text())
        self.entries = [e for e in self.document['datasets'] if e['task'] == task]
        if not self.entries:
            raise ValueError(f'No expert demonstration dataset configured for {task}')
        self.identities = []
        for e in self.entries:
            if e['split'] not in {'train', 'val'}:
                raise ValueError('Expert exploration cannot read test demonstrations')
            path = (self.path.parent / e['path']).resolve()
            if 'test' in path.parts or not path.is_file():
                raise ValueError(f'Missing or forbidden demonstration file: {path}')
            if not e.get('episodes') or len(set(e['episodes'])) != len(e['episodes']):
                raise ValueError('Demonstration manifest must explicitly list unique episode IDs')
            import h5py
            with h5py.File(path, 'r') as h5:
                for episode in e['episodes']:
                    if f'episode_{episode}' not in h5:
                        raise ValueError(f'Missing expert episode {episode} in {path}')
            e['path'] = str(path)
            self.identities.append({'path': str(path), 'size': path.stat().st_size,
                                    'mtime_ns': path.stat().st_mtime_ns, 'split': e['split'], 'episodes': e['episodes']})
        self.fingerprint = hashlib.sha256(json.dumps(self.identities, sort_keys=True).encode()).hexdigest()

    def validate_exploration_split(self, dataset, episodes):
        for entry in self.entries:
            if entry["split"] == "val" and (dataset != "val" or not set(entry["episodes"]).issubset(episodes)):
                raise ValueError("Validation demonstrations must belong to the configured exploration episodes, not confirmation scenes")

    def list(self):
        return [{'dataset_id': i, 'task': self.task, 'split': e['split'], 'episodes': e['episodes'],
                 'source': e.get('source', 'user-provided expert dataset'), 'offline_only': True}
                for i, e in enumerate(self.entries)]

    def read(self, dataset_id, episode, steps=None):
        if type(dataset_id) is not int or not 0 <= dataset_id < len(self.entries):
            raise ValueError('Unknown demonstration dataset')
        e = self.entries[dataset_id]
        if episode not in e['episodes']:
            raise ValueError('Episode outside the expert manifest')
        path = Path(e['path']); identity = self.identities[dataset_id]
        if (path.stat().st_size, path.stat().st_mtime_ns) != (identity['size'], identity['mtime_ns']):
            raise ValueError('Demonstration dataset changed since preflight')
        import h5py
        import numpy as np
        def value(group, key):
            if key not in group: return None
            v = group[key][()]
            if isinstance(v, bytes): return v.decode('utf-8')
            if isinstance(v, np.ndarray):
                return [x.decode() if isinstance(x, bytes) else x for x in v.tolist()] if v.ndim else v.item()
            return v.item() if hasattr(v, 'item') else v
        with h5py.File(path, 'r') as h5:
            group = h5[f'episode_{episode}']
            available = sorted(int(k.split('_')[1]) for k in group if k.startswith('timestep_'))
            if not available: raise ValueError('Expert episode has no frames')
            selected = steps if steps is not None else [available[i] for i in np.linspace(0, len(available)-1, min(6, len(available)), dtype=int)]
            if not 1 <= len(selected) <= 8 or any(s not in available for s in selected):
                raise ValueError('Select 1..8 existing demonstration timesteps')
            records, images = [], []
            for step in selected:
                g = group[f'timestep_{step}']
                rec = {'step': step, 'joint_state': value(g, 'obs/joint_state'),
                       'expert_action': value(g, 'action/joint_action'),
                       'feedback': {k: value(g, 'info/' + k) for k in ('is_completed', 'is_video_demo', 'is_subgoal_boundary', 'simple_subgoal')}}
                for camera in ('front_rgb', 'wrist_rgb'):
                    if 'obs/' + camera in g:
                        rec[camera + '_image_index'] = len(images)
                        images.append(np.asarray(g['obs/' + camera][()]))
                records.append(rec)
            return {'task': self.task, 'dataset_id': dataset_id, 'split': e['split'], 'episode': episode,
                    'task_goal': value(group, 'setup/task_goal'), 'available_steps': available,
                    'records': records, 'offline_only': True, 'provenance': identity}, images
