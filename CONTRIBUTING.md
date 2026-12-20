# How to Contribute

## Contributor License Agreement

Contributions to this project must be accompanied by a Contributor License
Agreement. You (or your employer) retain the copyright to your contribution,
this simply gives us permission to use and redistribute your contributions as
part of the project. Head over to <https://cla.developers.google.com/> to see
your current agreements on file or to sign a new one.

You generally only need to submit a CLA once, so if you've already submitted one
(even if it was for a different project), you probably don't need to do it
again.

## Code reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://help.github.com/articles/about-pull-requests/) for more
information on using pull requests.

## Community Guidelines

This project follows [Google's Open Source Community
Guidelines](https://opensource.google/conduct/).

## Development setup

```bash
pip install -e ".[dev]"
pytest -q                                  # CPU only, no network
python scripts/render_tables.py --check    # README.md, docs/benchmarks.md & docs/results.md vs results/paper_tables.json
```

## Checklist for a change

- [ ] `pytest -q` passes, including `tests/test_import_hygiene.py` and `tests/test_release_hygiene.py`.
- [ ] A new module has its own test, and the whole suite was run, not only the new test.
- [ ] The core still imports with numpy alone; a new dependency is an extra in `pyproject.toml`, imported where it
      is used.
- [ ] A failure of a simulator, server or model endpoint raises `InfrastructureError` and is not recorded as a
      failed episode.
- [ ] Nothing learns from test seeds; a new benchmark declares disjoint `train_seeds` and `test_seeds`.
- [ ] No internal names, cluster paths, job ids, keys or tokens in any file, docstrings and comments included.
- [ ] No number is typed into `README.md`, `docs/benchmarks.md`, or `docs/results.md`: rendered tables come from
      `results/paper_tables.json` and benchmark specs (`python scripts/render_tables.py --write`).
- [ ] A benchmark's status says what this repository can show. "Verified" means a test here runs it.
- [ ] Frozen programs are added, not edited (`xharness freeze`, `xharness evolve --out`).
- [ ] Code that can move a real robot keeps every gate listed in `docs/benchmarks.md`.

The invariants behind this list, and the reasons for them, are in [AGENTS.md](AGENTS.md).
