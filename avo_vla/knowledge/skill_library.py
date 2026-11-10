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

"""Immutable, evidence-bound skills. Legacy hand-authored modules are not auto-imported."""
import json
import errno
import shutil
import tempfile
from pathlib import Path
from avo_vla.evolution.experiment_store import atomic_json, source_hash
from avo_vla.evolution.packages import read_package, write_package, package_hash

class SkillLibrary:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def snapshot(self, target):
        target = Path(target)
        if target.exists():
            return json.loads(target.read_text())
        records = []
        for p in sorted(self.root.glob('*/skill.json')):
            item = json.loads(p.read_text())
            files, main, root = read_package(p.parent)
            if package_hash(files, main) != item['package_hash']:
                raise ValueError('Skill library integrity failure')
            records.append(item)
        atomic_json(target, records)
        return records

    def search(self, snapshot, query='', limit=10):
        terms = query.lower().split()
        return [item for item in snapshot if all(t in json.dumps(item).lower() for t in terms)][:max(1, min(int(limit), 50))]

    def load(self, snapshot, skill_id):
        item = next((x for x in snapshot if x['skill_id'] == skill_id), None)
        if not item: raise ValueError('Skill is not in this run\'s frozen knowledge snapshot')
        files, main, _ = read_package(self.root / skill_id)
        if package_hash(files, main) != item['package_hash']:
            raise ValueError('Published skill changed')
        item = dict(item)
        attachments = item.get('attachments', {})
        if attachments:
            notes = {}
            for name, digest in attachments.items():
                path = self.root / skill_id / name
                if path.is_symlink() or not path.resolve().is_relative_to((self.root / skill_id).resolve()):
                    raise ValueError('Skill documentation escaped library')
                text = path.read_text()
                if source_hash(text) != digest: raise ValueError('Skill documentation changed')
                notes[name] = text
            item['documentation'] = notes
        return item, files, main

    def publish(self, store, candidate_id, description, applicability, limitations, dependencies=None, documentation=None, tests=None):
        meta, _, entry = store.candidate(candidate_id)
        if meta['status'] != 'accepted' or not meta.get('verdict', {}).get('accepted'):
            raise ValueError('Only a candidate with a complete accepted paired comparison can become a verified skill')
        if not all(isinstance(v, str) and v.strip() for v in (description, applicability, limitations)):
            raise ValueError('Supply description, applicability and limitations')
        files, main, _ = read_package(entry)
        from avo_vla.evolution.packages import safe_name
        external = documentation is not None or tests is not None
        attachments = {}
        if external:
            if not isinstance(documentation, str) or not documentation.strip() or len(documentation) > 32000:
                raise ValueError('Provide Agent-authored documentation, at most 32000 characters')
            if not isinstance(tests, dict) or not tests:
                raise ValueError('Provide executable Agent-authored tests')
            validation_files = dict(files)
            for name, text in tests.items():
                name = safe_name(name)
                if not name.startswith('tests/') or not name.endswith('.py'):
                    raise ValueError('Skill tests must be tests/test_*.py modules')
                if name in files and files[name] != text:
                    raise ValueError('Completion cannot replace an evaluated package file')
                validation_files[name] = text
                attachments['skill_documentation/' + name] = text
            attachments['skill_documentation/SKILL.md'] = documentation
        else:
            if 'SKILL.md' not in files or not files['SKILL.md'].strip():
                raise ValueError('Candidate needs Agent-authored SKILL.md; use complete_skill after evaluation')
            tests = {p: text for p, text in files.items() if p.startswith('tests/') and p.endswith('.py')}
            if not tests: raise ValueError('A verified skill requires package tests')
            validation_files = files
        if any(name in files for name in attachments):
            raise ValueError('Skill attachments cannot overwrite evaluated files')
        from avo_vla.evolution.code_verifier import CodeVerifier
        # New documentation/tests are checked separately. Runtime files and the
        # runtime bundle hash remain EXACTLY the ones evaluated by the harness.
        with tempfile.TemporaryDirectory(prefix='skill_checks_') as temp:
            validation_entry = write_package(temp, validation_files, main)
            for test in tests:
                valid, error = CodeVerifier.verify_package(validation_entry, store.manifest['config']['policy'], diagnostic=test)
                if not valid: raise ValueError(f'Skill diagnostic failed: {error}')
        evidence = json.loads(Path(meta['evaluation']).read_text())
        if not evidence['metrics']['complete'] or evidence['code_hash'] != meta['code_hash']:
            raise ValueError('Skill evidence does not match the accepted candidate')
        digest = package_hash(files, main)
        skill_id = digest
        record = {'skill_id': skill_id, 'package_hash': digest, 'entrypoint': main,
                  'description': description, 'applicability': applicability, 'limitations': limitations,
                  'dependencies': dependencies or [], 'author': 'exploration_agent',
                  'candidate_id': candidate_id, 'candidate_hash': meta['code_hash'], 'parent': meta['parent'],
                  'runtime_files': {name: source_hash(text) for name, text in files.items()},
                  'source_run': str(store.root), 'policy': store.manifest['config']['policy'],
                  'protocol': evidence['protocol'], 'metrics': evidence['metrics'],
                  'evidence_hash': source_hash(json.dumps(evidence, sort_keys=True)),
                  'transfer_validated': False,
                  'attachments': {name: source_hash(text) for name, text in attachments.items()}}
        target = self.root / skill_id
        if not target.exists():
            temp = Path(tempfile.mkdtemp(prefix='.publish_', dir=self.root))
            try:
                write_package(temp, files, main)
                for name, text in attachments.items():
                    dest = temp / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(text)
                atomic_json(temp / 'evidence.json', evidence)
                atomic_json(temp / 'skill.json', record)
                try: temp.rename(target)
                except OSError as exc:
                    if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not target.is_dir(): raise
                    record = json.loads((target / "skill.json").read_text())
            finally:
                if temp.exists(): shutil.rmtree(temp)
        else:
            record = json.loads((target / 'skill.json').read_text())
        store.record({'event': 'skill_published', 'skill': record})
        store.manifest.setdefault('published_skills', [])
        if skill_id not in store.manifest['published_skills']:
            store.manifest['published_skills'].append(skill_id)
        store.save()
        return record
