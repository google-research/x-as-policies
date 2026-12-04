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
"""Release hygiene: what must hold for every tracked file before this repository is published.

No internal names, paths or job ids; no secrets; no large files; license headers; documents whose links resolve
and whose numbers come from results/paper_tables.json; a numpy-only core; frozen programs that match their
manifests; examples that run.
"""
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".txt", ".ini", ".yml", ".yaml", ".cfg", ".example", ""}
# The two files that must spell the banned names to ban them.
PATTERN_FILES = {"tests/test_release_hygiene.py", "tests/test_import_hygiene.py"}
MAX_FILE_BYTES = 1_500_000
MAX_ASSETS_BYTES = 5_000_000


def tracked():
    """Tracked files plus untracked ones that are not ignored (what a commit would contain)."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        files = [f for f in out.splitlines() if (ROOT / f).is_file()]
    except (OSError, subprocess.CalledProcessError):
        files = []
    if not files:                                       # not a checkout: every file below the root
        skip = {".git", ".venv", "build", "dist", "__pycache__"}
        files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                 if p.is_file() and not (set(p.relative_to(ROOT).parts) & skip) and ".egg-info" not in str(p)]
    return sorted(files)


def text_files():
    return [f for f in tracked() if Path(f).suffix in TEXT_SUFFIXES and f not in PATTERN_FILES]


def read(path):
    return (ROOT / path).read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- internal names, paths, job ids
BANNED = {
    "a removed package": r"\bavo_vla\b|\be8agent\b|\be9bevo\b|\bms3agent\b|\bXPolicyLab\b|\bx2vb\b",
    "an experiment code": r"\bE(?:1|7|8|10|11|13)(?:-[AB][0-9]?)?(?:'s)?\b(?![0-9])|\be5 (?:fix|T-)|\bT-Perc3D\b",
    "a version tag": r"\bv8\.?[0-9]\b|\bv82\b|\bv7[._]?[0-9]\b|\bv73\b|\bxhv[0-9]|\bXH_?V[0-9]|\bRev 2\b|\bREV2\b",
    "an internal brief": r"\bBrief 1[0-9]{2}\b|\bdesign section [0-9]\b",
    "an internal script path": r"\bscripts/(?:e[0-9]+|x2|simpler)\b|\btracks/(?:rc|lb|rt|mm|ms)\b|\bcheck_track\b|"
                               r"\btest_track\b|\bvla_server\.sh\b",
    "a machine path": r"/usr/local/google|/home/[a-z]|\byuxianglai\b|/cns/|/google/src",
    "an internal project name": r"vla-policy-study|vla-policy-github|real-yam-xharness",
    "a cluster or job reference": r"\ba3m\b|\bsbatch\b|\bsqueue\b|\b(?:job|smoke|probe)s? [0-9]{5,6}\b|"
                                  r"\blogin node\b",
    "an internal tool or link": r"cloudcode|CLOUDCODE|corp\.google|\bgo/[a-z]|\bb/[0-9]{6}",
    "a retired environment variable": r"\bE8_VLA_URL\b|\bLB_COND\b|\bLIBERO_COND\b|\bSIM_UNIT\b|\bVB_UNIT\b|"
                                      r"\bREAL_YAM_[A-Z_]+\b|\bYAM_BRIDGE\b",
    "a lab identifier": r"\bkewalk[0-9]*\b|\byam-lid\b|\bckpt_all[0-9]+\b|\bnorm_stats_all[0-9]+\b",
    "an overclaim or a venue": r"\bSOTA\b|state-of-the-art|100% beginner|\bCVPR\b|\bICLR\b|\bNeurIPS\b|"
                               r"under review|camera-ready",
}


# A test may name a retired variable to check that nothing reads it any more.
ONLY_OUTSIDE_TESTS = {"a retired environment variable"}


@pytest.mark.parametrize("what", sorted(BANNED))
def test_no_tracked_file_contains(what):
    pattern = re.compile(BANNED[what])
    hits = []
    for path in text_files():
        if what in ONLY_OUTSIDE_TESTS and path.startswith("tests/"):
            continue
        for number, line in enumerate(read(path).splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path}:{number}: {line.strip()[:120]}")
    assert not hits, f"{what}:\n" + "\n".join(hits[:20])


def test_file_names_carry_no_internal_names():
    pattern = re.compile(r"v8|v7|xhv|e8|x2|a3m|scratch|tmp", re.I)
    bad = [f for f in tracked() if pattern.search(Path(f).name) and not f.startswith("assets/")]
    assert not bad, bad
    assert len(tracked()) > 120                          # the scan saw the repository, not an empty list


SECRETS = (r"AIza[0-9A-Za-z_\-]{35}", r"\bsk-[A-Za-z0-9_\-]{20,}", r"\bghp_[A-Za-z0-9]{36}", r"\bxox[abp]-[A-Za-z0-9-]+",
           r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"\"private_key\"\s*:", r"\bAKIA[0-9A-Z]{16}\b",
           r"(?i:api[_-]?key|token|secret)\s*[=:]\s*[\"'][A-Za-z0-9_\-]{24,}[\"']")


def test_no_secrets():
    pattern = re.compile("|".join(SECRETS))
    hits = [f"{path}:{n}" for path in text_files() for n, line in enumerate(read(path).splitlines(), 1)
            if pattern.search(line)]
    assert not hits, hits
    env = read(".env.example")
    filled = [line for line in env.splitlines() if "=" in line and not line.startswith("#") and line.split("=", 1)[1]]
    assert not filled, filled                            # the example file holds names, never values


def test_file_sizes():
    sizes = {f: (ROOT / f).stat().st_size for f in tracked()}
    big = {f: s for f, s in sizes.items() if s > MAX_FILE_BYTES}
    assert not big, big
    assets = sum(s for f, s in sizes.items() if f.startswith("assets/"))
    assert 1_000_000 < assets <= MAX_ASSETS_BYTES, assets
    binaries = [f for f in sizes if Path(f).suffix in (".npz", ".npy", ".pt", ".pth", ".mp4", ".h5", ".pkl", ".zip")]
    assert not binaries, binaries


def test_every_python_file_has_the_license_header():
    missing = []
    for path in tracked():
        if path.endswith(".py"):
            head = read(path).splitlines()[:16]
            if not any("Copyright" in line and "Google LLC" in line for line in head[:3]) or not any(
                    "Apache License, Version 2.0" in line for line in head):
                missing.append(path)
    assert not missing, missing
    assert (ROOT / "LICENSE").is_file() and (ROOT / "THIRD_PARTY_NOTICES.md").is_file()


# ---------------------------------------------------------------- documents
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


def slug(heading):
    text = re.sub(r"[`*_]", "", heading.strip().lower())
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", text))


def markdown_files():
    return [f for f in tracked() if f.endswith(".md")]


@pytest.mark.parametrize("path", markdown_files())
def test_markdown_links_and_images_resolve(path):
    text = read(path)
    anchors = {slug(m) for m in re.findall(r"^#{1,6}\s+(.*)$", text, re.M)}
    broken = []
    for target in LINK.findall(re.sub(r"```.*?```", "", text, flags=re.S)):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        file_part, _, anchor = target.partition("#")
        if not file_part:
            if anchor not in anchors:
                broken.append(target)
            continue
        other = (ROOT / path).parent / file_part
        if not other.exists():
            broken.append(target)
        elif anchor and other.suffix == ".md":
            theirs = {slug(m) for m in re.findall(r"^#{1,6}\s+(.*)$", other.read_text(encoding="utf-8"), re.M)}
            if anchor not in theirs:
                broken.append(target)
    assert not broken, broken


def test_documents_exist_and_old_ones_are_gone():
    for name in ("README.md", "AGENTS.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "programs/README.md",
                 "docs/HUMAN_GUIDE.md", "docs/AGENT_HANDOFF.md", "docs/benchmarks.md", "docs/policies_and_tools.md",
                 "docs/extending.md", "docs/results.md", ".env.example", "results/paper_tables.json"):
        assert (ROOT / name).is_file(), name
    for gone in ("docs/AGENT_REFERENCE.md", "docs/architecture.md", "docs/quickstart.md", "avo_vla"):
        assert not (ROOT / gone).exists(), gone
    readme = read("README.md")
    results_doc = read("docs/results.md")
    order = ["## 🚀 Quickstart", "## 🧩 Architecture & Program Contract", "## 📚 Documentation", "## 📝 Citation",
             "## 📄 License and disclaimer"]
    places = [readme.index(title) for title in order]
    assert places == sorted(places)
    assert "assets/x-harness-mark.svg" in readme and (ROOT / "assets" / "x-harness-mark.svg").is_file()
    for figure in ("fig1_overview.png", "fig2_harness.png"):
        assert f"assets/{figure}" in readme and (ROOT / "assets" / figure).is_file(), figure
    for figure in ("fig_action.png", "fig_context.png", "fig_online.png", "fig_forms.png", "fig_runtime.png",
                   "fig_improve.png", "fig_where.png", "fig_supp_validation.png",
                   "fig_qualitative_rd.jpg", "fig_qualitative_rc.jpg", "fig_real_yam.jpg"):
        assert f"../assets/{figure}" in results_doc and (ROOT / "assets" / figure).is_file(), figure
    human_guide = read("docs/HUMAN_GUIDE.md")
    for figure in ("fig1_overview.png", "fig2_harness.png"):
        assert f"../assets/{figure}" in human_guide, figure
    agents = read("AGENTS.md")
    assert len(re.findall(r"^\d+\. \*\*", agents, re.M)) == 11          # the eleven invariants
    assert "technical report" in readme.lower() and "@article" in readme and "arXiv preprint arXiv:2611.34778" in readme


def render_tables():
    spec = importlib.util.spec_from_file_location("render_tables", ROOT / "scripts" / "render_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readme_numbers_are_the_results_file():
    module = render_tables()
    rendered = module.blocks()
    for name in module.BLOCKS:
        doc_text = module.TARGETS[name].read_text(encoding="utf-8")
        assert module.split(doc_text, name)[1] == rendered[name], f"block {name} in {module.TARGETS[name].name} " \
                                                                  "differs: run python scripts/render_tables.py --write"
    results_doc = read("docs/results.md")
    data = json.loads(read("results/paper_tables.json"))
    table = data["table2"]
    assert len(table["top"]) == 11 and len(table["bottom"]) == 5 and len(data["table1"]["rows"]) == 7
    assert set(table["footnotes"]) == {"†", "‡", "§", "¶", "‖"} and set(data["table1"]["takeaways"]) == {
        f"T{i}" for i in range(1, 8)}
    for row in table["top"]:                             # every value of the file is printed in docs/results.md
        for key in ("official", "rerun", "flash", "sonnet", "opus"):
            if row[key] is not None:
                assert f"{row[key]:.1f}" in results_doc, (row["benchmark"], key)
        best = max((row[k], k) for k in ("flash", "sonnet", "opus"))[1]
        assert row["best"] == best, row["benchmark"]
        if row["gain"] is not None and row["rerun"] is not None:        # Gain: Opus minus Rerun, unrounded
            assert abs((row["opus"] - row["rerun"]) - row["gain"]) <= 0.11, row["benchmark"]
    for row in table["bottom"]:                          # Gain: best tier minus Official
        tiers = [row[k] for k in ("offline", "semi_online", "full_online") if row[k] is not None]
        assert abs((max(tiers) - row["official"]) - row["gain"]) <= 0.11, row["setting"]
    paper_tasks = sum(int(re.search(r"\((\d+)", r["benchmark"]).group(1)) for r in table["top"]
                      if not r["benchmark"].startswith(("LIBERO-PRO", "RoboDojo (42)")) ) + 42
    assert paper_tasks == data["scale"]["tasks"] == 267
    from x_harness.benchmarks import list_specs
    assert sum(s.paper_tasks for s in list_specs()) == data["scale"]["tasks"]
    from x_harness.policies import POLICY_CATALOG
    assert len(POLICY_CATALOG) == data["scale"]["policy_checkpoints"]


def test_benchmark_statuses_in_documents_match_the_code():
    from x_harness.benchmarks import STATUSES, list_specs
    guide = read("docs/benchmarks.md")
    for status in STATUSES:
        assert status in guide, status
    for spec in list_specs():
        assert (f"`{spec.name}`" in guide or spec.name in guide), spec.name
        tasks = importlib.import_module(f"x_harness.benchmarks.{spec.name}.tasks").TASKS
        assert set(spec.example_tasks) <= set(tasks), spec.name


# ---------------------------------------------------------------- packaging
def test_the_core_depends_on_numpy_only():
    project = read("pyproject.toml")
    core = re.search(r"^dependencies = \[(.*?)\]", project, re.S | re.M).group(1)
    assert re.findall(r'"([^"]+)"', core) == ["numpy>=1.24"]
    assert 'xharness = "x_harness.cli:main"' in project and 'include = ["x_harness*"]' in project
    requirements = [line for line in read("requirements.txt").splitlines() if line and not line.startswith("#")]
    assert requirements == ["numpy>=1.24"]
    import x_harness
    assert f'version = "{x_harness.__version__}"' in project
    ignored = read(".gitignore")
    for entry in (".venv/", "build/", "dist/", "*.egg-info/", "__pycache__/", ".env"):
        assert entry in ignored, entry


# ---------------------------------------------------------------- frozen programs and examples
def frozen_programs():
    return sorted(str(p.relative_to(ROOT)) for p in (ROOT / "programs").rglob("*.py"))


@pytest.mark.parametrize("path", frozen_programs())
def test_frozen_programs_match_their_manifests_and_scores(path, tmp_path):
    from x_harness.benchmarks import make_benchmark
    from x_harness.harness.evolution import load_frozen
    from x_harness.harness.runner import evaluate
    source, entry = load_frozen(ROOT / path)             # raises when the text is not the frozen one
    assert entry is not None, f"{path} has no entry in its FROZEN.json"
    benchmark = make_benchmark(entry["benchmark"], allow_test=True, test_log=tmp_path / "access.jsonl")
    train = evaluate(benchmark, source, entry["task"], entry["train_seeds"])
    assert train["successes"] == entry["scores"]["final"]["successes"] and train["n"] == entry["scores"]["final"]["n"]
    test = evaluate(benchmark, source, entry["task"], benchmark.seeds("test"), split="test")
    expected = 0 if (entry["task"], Path(path).name) == ("button_unmask_swap", "policy_alone.py") else test["n"]
    assert test["successes"] == expected, (path, test["successes"])
    assert all(r["vlm_calls"] == 0 for r in test["episodes"])          # Offline: no model call at test time
    assert max(r["latency"]["get_action"]["median_ms"] for r in test["episodes"]) < 50


def test_every_program_directory_has_a_manifest():
    assert len(frozen_programs()) == 6
    for directory in {str(Path(p).parent) for p in frozen_programs()}:
        doc = json.loads(read(f"{directory}/FROZEN.json"))
        assert doc["schema"] == 1 and set(doc["programs"]) == {Path(p).name for p in frozen_programs()
                                                               if str(Path(p).parent) == directory}


EXAMPLES = sorted(p.name for p in (ROOT / "examples").glob("0*.py"))


@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_run(name, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-B", str(ROOT / "examples" / name)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert len(done.stdout.splitlines()) >= 4 and not list(tmp_path.iterdir())     # prints, and leaves no file


def test_there_are_five_examples():
    assert [n[:2] for n in EXAMPLES] == ["01", "02", "03", "04", "05"]
