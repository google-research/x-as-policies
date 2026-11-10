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

"""Cross-task skill bundler & isolated subprocess validator (`shared_skills.py`).

Embeds task-neutral 3D geometry, OBB motion, in-hand pose, micro-search, and ROI/commit-gate
primitives alongside distilled `EXPORT_SKILLS` functions and dry-runs candidate tools in a sandboxed child.
"""
import ast
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import types as _types

HERE = Path(__file__).resolve().parent
_B72_LAYER_SRC = '"""X-Harness v7.2 bank wrapper (U4 + U5 + U9): a thin layer over the frozen xhv7_shared/v7_interactive_bank (never\nedited). install(IB) patches the loaded bank module in place, in the v7.2 processes only (both drivers reach the bank\nthrough sys.modules["v7_interactive_bank"]):\n  MAX_TOOLS_CHARS          120000 (v7: 80000); tools_problems reads it at call time\n  shared_module_text       v7\'s text with v7_2_runtime_ext.py embedded (_V72_EXT_SRC, V7_2_META) and installed right\n                           after geo and v7 load, before agent_tools.py runs\n  validate_tools           v7\'s validation, its isolated child run through this file (--validate-tools), which loads\n                           the frozen bank by path and installs the extension on the child\'s geo / runtime the same way\nAPI_ADDENDUM is the task-neutral reference of the additions; the v7.2 texts append it to what the REPL agent and the\noptimizer read, and ensure_ext gives every v7.2 REPL episode a shared_skills.py that carries exactly this one extension:\na v7-built one (RD\'s base_v7) is embedded; a v7.1-built one (RC\'s base_v7_1) has v7_1_bank\'s embedded lines taken out\n(strip_v71, the exact inverse of v7_1_bank.embed, checked by rebuilding the v7.1 text) and is then embedded. Standard\nlibrary only (the extension itself imports numpy where it runs).\n"""\nimport ast\nimport hashlib\nimport importlib.util\nimport io\nimport json\nimport os\nimport subprocess\nimport sys\nimport tempfile\nfrom pathlib import Path\n\nHERE = Path(__file__).resolve().parent\nEXT_PATH = HERE.parent / "primitives" / "obb_motion.py"\nMAX_TOOLS_CHARS = 120000\nV7_MAX_TOOLS_CHARS = 80000\nLOAD_ANCHOR = "\\nagent_skill, ctx_now, SkillProgram = v7.agent_skill, v7.ctx_now, v7.SkillProgram\\n"\nLIB_ANCHOR = "\\n_LIB_SOURCES = "\nINSTALL_LINES = \'v7_2 = _v7_module("shared_skills.v7_2", _V72_EXT_SRC)\\nv7_2.install(geo, v7)\\n\'\nMETA_MARK = "\\nV7_2_META = "\nSRC_MARK = "\\n_V72_EXT_SRC = "\n# v7_1_bank\'s embedded lines (xhv7_1_shared/v7_1_bank.py, frozen): what strip_v71 takes out of a v7.1-built text\nV71_INSTALL_LINES = \'v7_1 = _v7_module("shared_skills.v7_1", _V71_EXT_SRC)\\nv7_1.install(geo, v7)\\n\'\nV71_META_MARK = "\\nV7_1_META = "\nV71_SRC_MARK = "\\n_V71_EXT_SRC = "\n\nAPI_ADDENDUM = """V7.2 RUNTIME ADDITIONS (in shared_skills.geo and on ctx; generic for every task and embodiment):\n  geo.choose_arm(ctx, waypoints_xyz, contact=None) -> {"arm", "costs", "contact", "reason"}: on a two-arm robot the\n  arm whose worst reach from its base over all the waypoints is smallest (the lowest waypoint, the contact pose, weighs\n  more); on a one-arm robot that arm.\n  geo.guarded_move_chain(ctx, waypoints, arm=None, allow_arm_switch=True, max_switches=1, relieve_wrist=True,\n  retract_dz=0.08) (a generator) -> {"ok", "arm", "reached", "n", "switched", "relieved", "log"}: ctx.move_ee through\n  waypoints (each xyz, or {"xyz", "pitch_deg", "yaw_deg", "roll_deg"}); a refused move (outcome status "unreachable" or\n  "invalid") is retried once with the wrist relieved (pitch 0, yaw kept), and for a waypoint in the central band of a\n  two-arm robot the refused arm then retracts to its own side and the other arm runs the chain from its start.\n  geo.triangulate_3d(ctx, uv_by_cam, max_rms_m=0.01) -> {"xyz", "rms_m", "ok", "reason", "cams", "depth_residual_m",\n  ...}: the 3D point seen at one pixel (col, row) in each of two or more cameras ({camera name: (col, row)}), the least-\n  squares intersection of their calibrated rays (K, T_w2c), with each camera\'s depth residual where its depth is valid.\n  geo.guarded_grasp(ctx, target_xyz, arm=None, hover_dz=0.08, lift_dz=0.08, dz=0.01, recenter_m=0.006, max_retries=2,\n  angles=None) (a generator) -> {"ok", "status" (held | empty | wide | unverified | unreachable), "arm", "jaw",\n  "attempts", "xyz", "lifted", "jaw_after_lift"}: open, hover, descend (guarded_move_chain), close and read the jaw\n  against the embodiment\'s hold window; an empty grasp re-opens, steps dz lower and re-centers before the next try; it\n  lifts at the end.\n  geo.obb_3d(ctx, target, cam=None, min_pts=16, trim_q=0.05, erode_px=1, z_band_m=None), also ctx.obb_3d(target,\n  cam=None, ...) (plain, no actions) -> {"ok", "reason", "cam", "n_pts", "source", "xyz", "major_axis_xy",\n  "minor_axis_xy", "yaw_rad", "yaw_deg", "length_m", "width_m", "height_m", "extent_lwh", "elongation", "normal_xyz",\n  "tilt_deg", "align_yaw_deg", "grasp_yaw_deg", "eroded", "trimmed", "detection"}: the oriented 3D extent of one\n  object seen in camera cam (default "head" when the robot has it, else its first camera). target is a 2D mask of the\n  camera\'s image size, a detection dict with a "mask" (from vision.detect_masks; one with only a "box" gives reason\n  "no_mask"), or a noun phrase (one detect_masks call on the camera\'s image, the highest-scoring detection with a\n  mask). The mask is eroded by erode_px pixels, its pixels with valid depth become world points through\n  ctx.camera(cam), z_band_m keeps a height band (a pair (z_lo, z_hi) in meters, or one number b: the points within b\n  below the cloud\'s top), and depth outliers (mask pixels on the background or an occluder) are dropped, at most the\n  trim_q share on each side (trimmed True). xyz is the points\' median; yaw_deg is the angle of the horizontal long\n  axis from world +x, in (-90, 90]; length_m / width_m are the horizontal extents along and across it, height_m the\n  vertical extent; align_yaw_deg = yaw_deg (along the long axis) and grasp_yaw_deg = yaw_deg - 90 wrapped into\n  [-90, 90) (across it); normal_xyz is the upward normal of the points\' best-fit plane and tilt_deg its angle from\n  vertical. A miss is ok False with a reason ("not_detected", "no_mask", "no_depth", "too_few_points", ...), never an\n  exception. How a gripper\'s yaw_deg maps onto these world angles depends on the embodiment: check it once (e.g. in the\n  wrist camera) before relying on it.\n  ctx.hold(steps, note=""), ctx.call_vla(steps, instruction=None, note=""), ctx.move_ee(xyz, arm=None, note="",\n  **angles): the optional note is written into the action\'s note, so every trace shows it.\n  In a SkillProgram, self.ctx (also self._ctx) is the ctx that main(ctx) runs with (None before the first action).\n  Each ctx.event_keyframes item is {"env_step": the env step, "image": the scene camera\'s frame, "change": the fraction\n  of pixels that changed} (the episode\'s first frame also has "first": True).\n  agent_tools.py may be up to """ + str(MAX_TOOLS_CHARS) + " characters."\n\n\ndef sha256_text(text):\n    return hashlib.sha256(text.encode("utf-8")).hexdigest()\n\n\ndef ext_source():\n    return EXT_PATH.read_text(encoding="utf-8")\n\n\ndef embed(text, ext_src=None):\n    """v7\'s shared_skills.py text with the extension embedded and installed after geo and v7 (before lib and tools)."""\n    ext_src = ext_source() if ext_src is None else ext_src\n    if text.count(LOAD_ANCHOR) != 1 or text.count(LIB_ANCHOR) != 1:\n        raise ValueError("v7\'s shared_skills.py layout changed (the v7.2 anchors are not unique)")\n    if has_ext(text) or has_v71(text):\n        raise ValueError("embed takes a v7-built shared_skills.py (it already carries an extension)")\n    head = {"ext_sha256": sha256_text(ext_src), "max_tools_chars": MAX_TOOLS_CHARS}\n    text = text.replace(LIB_ANCHOR, f"{META_MARK}{head!r}{SRC_MARK}{ext_src!r}" + LIB_ANCHOR, 1)\n    return text.replace(LOAD_ANCHOR, LOAD_ANCHOR + INSTALL_LINES, 1)\n\n\ndef has_ext(text):\n    return META_MARK in text\n\n\ndef has_v71(text):\n    return V71_META_MARK in text\n\n\ndef strip_v71(text):\n    """The v7-built text a v7.1-built shared_skills.py was made from: v7_1_bank.embed\'s two places (the install lines\n    after LOAD_ANCHOR, the V7_1_META / _V71_EXT_SRC assignments before LIB_ANCHOR) taken out. Refused unless the block\n    is exactly those two literal assignments and putting them back rebuilds the given text byte for byte."""\n    if has_ext(text):\n        raise ValueError("strip_v71: the text already carries the v7.2 extension")\n    for mark, n in ((V71_META_MARK, 1), (V71_SRC_MARK, 1), (V71_INSTALL_LINES, 1), (LOAD_ANCHOR + V71_INSTALL_LINES, 1),\n                    (LIB_ANCHOR, 1)):\n        if text.count(mark) != n:\n            raise ValueError(f"strip_v71: {mark.strip()[:40]!r} is not unique in a v7.1-built shared_skills.py")\n    i_meta, i_lib = text.index(V71_META_MARK), text.index(LIB_ANCHOR)\n    block = text[i_meta:i_lib]\n    if not 0 < i_meta < text.index(V71_SRC_MARK) < i_lib:\n        raise ValueError("strip_v71: the v7.1 lines are not right before _LIB_SOURCES")\n    tree = ast.parse(block)\n    names = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]\n    if (names != ["V7_1_META", "_V71_EXT_SRC"] or len(tree.body) != 2 or\n            not all(isinstance(n.value, (ast.Dict, ast.Constant)) for n in tree.body)):\n        raise ValueError(f"strip_v71: the v7.1 block holds {names}, not V7_1_META and _V71_EXT_SRC")\n    out = text[:i_meta] + text[i_lib:]\n    out = out.replace(LOAD_ANCHOR + V71_INSTALL_LINES, LOAD_ANCHOR, 1)\n    rebuilt = out.replace(LIB_ANCHOR, block + LIB_ANCHOR, 1).replace(LOAD_ANCHOR, LOAD_ANCHOR + V71_INSTALL_LINES, 1)\n    if rebuilt != text or has_v71(out) or "_V71_EXT_SRC" in out or V71_INSTALL_LINES in out:\n        raise ValueError("strip_v71: taking the v7.1 lines out does not invert v7_1_bank.embed")\n    return out\n\n\ndef ensure_ext(text):\n    """text as is when it carries the v7.2 extension, else embed(text) of the v7-built text (a v7.1-built one through\n    strip_v71 first): the shared_skills.py a v7.2 REPL episode runs with."""\n    if has_ext(text):\n        return text\n    return embed(strip_v71(text) if has_v71(text) else text)\n\n\ndef install(IB):\n    """Patches the v7 bank module IB in place (idempotent). Returns IB."""\n    if getattr(IB, "V72_BANK", None):\n        return IB\n    if getattr(IB, "V71_BANK", None):\n        raise RuntimeError("v7_1_bank is installed on this bank module: one wrapper per process")\n    v7_text = IB.shared_module_text\n\n    def shared_module_text(base_text, meta, tools_src, geo_src=None, runtime_src=None):\n        """The v7.2 shared_skills.py: v7\'s text with v7_2_runtime_ext embedded (v7_2_bank.embed)."""\n        return embed(v7_text(base_text, meta, tools_src, geo_src, runtime_src))\n\n    def validate_tools(source, kind, python=None, skills_path=None, timeout=None):\n        return _validate(IB, source, kind, python, skills_path, timeout or IB.VALIDATE_TIMEOUT_S)\n\n    validate_tools.__doc__ = IB.validate_tools.__doc__\n    IB.V7_SHARED_MODULE_TEXT, IB.V7_VALIDATE_TOOLS = v7_text, IB.validate_tools\n    IB.MAX_TOOLS_CHARS = MAX_TOOLS_CHARS\n    IB.shared_module_text, IB.validate_tools = shared_module_text, validate_tools\n    IB.V72_BANK = sha256_text(ext_source())\n    return IB\n\n\ndef _validate(IB, source, kind, python, skills_path, timeout):\n    """v7_interactive_bank.validate_tools with the child run through this file."""\n    probs = IB.tools_problems(source)\n    if probs:\n        return {"ok": False, "problems": probs, "load_error": None, "functions": {}, "agent_functions": {}}\n    got = IB.extract_tools(source)\n    req = {"source": source, "kind": kind, "skills_path": skills_path or IB.V5.default_skills_path(),\n           "here": str(IB.HERE), "bank": str(Path(IB.__file__).resolve()), "ext": str(EXT_PATH),\n           "functions": [{"name": f["name"], "code": f["code"]} for f in got["functions"]],\n           "agent_functions": [{"name": f["name"], "code": f["code"], "example": f["example"]}\n                               for f in got["agent_functions"]]}\n    env = {k: v for k, v in os.environ.items() if k not in (IB.V5.ENV_PATH, IB.V5.ENV_SHA)}\n    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")\n    with tempfile.TemporaryDirectory(prefix="v72bank_") as tmp:\n        try:\n            p = subprocess.run([python or sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--validate-tools"],\n                               input=json.dumps(req), capture_output=True, text=True, timeout=timeout, cwd=tmp,\n                               env=env, preexec_fn=IB._limits)\n        except subprocess.TimeoutExpired:\n            return {"ok": False, "problems": [f"validation timed out after {timeout} s"], "load_error": None,\n                    "functions": {}, "agent_functions": {}}\n    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]\n    if p.returncode != 0 or not lines:\n        tail = (p.stderr.strip().splitlines() or ["no output"])[-1]\n        return {"ok": False, "problems": [f"validation exited {p.returncode}: {tail[:300]}"], "load_error": None,\n                "functions": {}, "agent_functions": {}}\n    res = json.loads(lines[-1])\n    res["rejected"] = got["rejected"]\n    return res\n\n\ndef _load_path(name, path):\n    spec = importlib.util.spec_from_file_location(name, str(path))\n    mod = importlib.util.module_from_spec(spec)\n    sys.modules[name] = mod\n    spec.loader.exec_module(mod)\n    return mod\n\n\ndef _child():\n    """The validation child: the frozen bank\'s _child with the extension installed on its geo / runtime right after\n    they load (before agent_tools.py runs)."""\n    data = sys.stdin.read()\n    req = json.loads(data)\n    IB = _load_path("v7_interactive_bank", req["bank"])\n    ext = _load_path("v7_2_runtime_ext", req["ext"])\n    load, mods = IB._load_file_module, {}\n\n    def load_and_install(name, path, extra=None):\n        mod = load(name, path, extra)\n        mods[name] = mod\n        if name == "v7_runtime_check":\n            ext.install(mods["v7_geo_check"], mod)\n        return mod\n\n    IB._load_file_module = load_and_install\n    sys.stdin = io.StringIO(data)\n    IB._child()\n\n'


def _load_path(name, path, register=True):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_b72_layer():
    mod = _types.ModuleType("v7_2_bank")
    mod.__file__ = __file__
    sys.modules['v7_2_bank'] = mod
    exec(compile(_B72_LAYER_SRC, "<obb_motion_bank_layer>", "exec"), mod.__dict__)
    return mod


B72 = sys.modules.get("v7_2_bank") or _build_b72_layer()
MAX_TOOLS_CHARS = 120000
LOAD_ANCHOR, LIB_ANCHOR = B72.LOAD_ANCHOR, B72.LIB_ANCHOR
META_MARK = "\nV7_3_META = "
SRC_MARK = "\n_V73_EXT_SRCS = "
EXT_NAMES = ("v7_2_runtime_ext", "v7_3_inhand_geometry", "v7_3_micro_search", "v7_3_runtime_ext")
INSTALL_LINES73 = ('v7_2 = _v7_module("shared_skills.v7_2", _V73_EXT_SRCS["v7_2_runtime_ext"])\n'
                   'v7_3_inhand = _v7_module("shared_skills.v7_3_inhand", _V73_EXT_SRCS["v7_3_inhand_geometry"])\n'
                   'v7_3_micro = _v7_module("shared_skills.v7_3_micro", _V73_EXT_SRCS["v7_3_micro_search"])\n'
                   'v7_3 = _v7_module("shared_skills.v7_3", _V73_EXT_SRCS["v7_3_runtime_ext"])\n'
                   'v7_3.install(geo, v7, v72=v7_2, inhand=v7_3_inhand, micro=v7_3_micro)\n')
FOREIGN_META = re.compile(r"\nV7_\d+_META = ")
sha256_text = B72.sha256_text


def ext_paths():
    prim = HERE.parent / "primitives"
    return {
        "v7_2_runtime_ext": Path(B72.EXT_PATH),
        "v7_3_inhand_geometry": prim / "inhand_geometry.py",
        "v7_3_micro_search": prim / "micro_search.py",
        "v7_3_runtime_ext": prim / "runtime_ext.py",
    }


def ext_sources():
    return {n: p.read_text(encoding="utf-8") for n, p in ext_paths().items()}


def ext_sha256(sources=None):
    sources = ext_sources() if sources is None else sources
    return sha256_text("".join(sources[n] for n in EXT_NAMES))


def _ext_version(src):
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["EXT_VERSION"] and
                isinstance(node.value, ast.Constant)):
            return node.value.value
    raise ValueError("v7_3_runtime_ext has no literal EXT_VERSION")


def head73(sources=None):
    sources = ext_sources() if sources is None else sources
    if tuple(sources) != EXT_NAMES:
        raise ValueError(f"the v7.3 block embeds {EXT_NAMES}, in that order (got {tuple(sources)})")
    return {"ext_sha256": ext_sha256(sources), "sources": {n: sha256_text(s) for n, s in sources.items()},
            "max_tools_chars": MAX_TOOLS_CHARS, "ext_version": _ext_version(sources["v7_3_runtime_ext"])}


def has_ext73(text):
    return META_MARK in text


def has_v72(text):
    return B72.META_MARK in text


def has_v71(text):
    return B72.V71_META_MARK in text


def embed73(text, sources=None):
    """v7's shared_skills.py text with the four modules embedded and installed after geo and v7 (before lib, tools)."""
    sources = ext_sources() if sources is None else sources
    if text.count(LOAD_ANCHOR) != 1 or text.count(LIB_ANCHOR) != 1:
        raise ValueError("v7's shared_skills.py layout changed (the v7.3 anchors are not unique)")
    if FOREIGN_META.search(text) or SRC_MARK in text:
        raise ValueError("embed73 takes a v7-built shared_skills.py (it already carries an extension)")
    block = f"{META_MARK}{head73(sources)!r}{SRC_MARK}{dict(sources)!r}"
    text = text.replace(LIB_ANCHOR, block + LIB_ANCHOR, 1)
    return text.replace(LOAD_ANCHOR, LOAD_ANCHOR + INSTALL_LINES73, 1)


def _block(text, meta_mark, src_mark, install, names, what):
    """(the text without the block and its install lines, the block); the checks of v7_2_bank.strip_v71."""
    for mark in (meta_mark, src_mark, install, LOAD_ANCHOR + install, LIB_ANCHOR):
        if text.count(mark) != 1:
            raise ValueError(f"{what}: {mark.strip()[:40]!r} is not unique")
    i_meta, i_lib = text.index(meta_mark), text.index(LIB_ANCHOR)
    if not 0 < i_meta < text.index(src_mark) < i_lib:
        raise ValueError(f"{what}: the block is not right before _LIB_SOURCES")
    block = text[i_meta:i_lib]
    tree = ast.parse(block)
    got = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
    if got != list(names) or len(tree.body) != 2 or not all(isinstance(n.value, (ast.Dict, ast.Constant))
                                                            for n in tree.body):
        raise ValueError(f"{what}: the block holds {got}, not {list(names)}")
    out = text[:i_meta] + text[i_lib:]
    return out.replace(LOAD_ANCHOR + install, LOAD_ANCHOR, 1), block


def strip_v72(text):
    """The v7-built text a v7.2-built shared_skills.py was made from (v7_2_bank.embed's two places taken out)."""
    if has_ext73(text) or has_v71(text):
        raise ValueError("strip_v72: the text carries another extension block")
    out, block = _block(text, B72.META_MARK, B72.SRC_MARK, B72.INSTALL_LINES, ("V7_2_META", "_V72_EXT_SRC"),
                        "strip_v72")
    rebuilt = out.replace(LIB_ANCHOR, block + LIB_ANCHOR, 1).replace(LOAD_ANCHOR, LOAD_ANCHOR + B72.INSTALL_LINES, 1)
    if rebuilt != text or has_v72(out) or "_V72_EXT_SRC" in out or B72.INSTALL_LINES in out:
        raise ValueError("strip_v72: taking the v7.2 lines out does not invert v7_2_bank.embed")
    return out


def embedded73(text):
    """(head, sources) of a v7.3 text's block, checked: the layout of embed73 and head == head73(sources)."""
    if has_v72(text) or has_v71(text) or len(FOREIGN_META.findall(text)) != 1:
        raise ValueError("embedded73: the text carries another extension block")
    _, block = _block(text, META_MARK, SRC_MARK, INSTALL_LINES73, ("V7_3_META", "_V73_EXT_SRCS"), "embedded73")
    head, sources = (ast.literal_eval(n.value) for n in ast.parse(block).body)
    if not isinstance(sources, dict) or tuple(sources) != EXT_NAMES or head != head73(sources):
        raise ValueError("embedded73: V7_3_META does not match the embedded sources")
    return head, sources


def ensure_ext73(text):
    """text as is when it carries the v7.3 block, else embed73 of the v7-built text it was made from."""
    if has_ext73(text):
        embedded73(text)
        return text
    if has_v72(text) and has_v71(text):
        raise ValueError("ensure_ext73: the text carries both the v7.1 and the v7.2 block")
    base = strip_v72(text) if has_v72(text) else B72.strip_v71(text) if has_v71(text) else text
    return embed73(base)


def install(IB):
    """Patches the v7 bank module IB in place (idempotent). Returns IB."""
    if getattr(IB, "V73_BANK", None):
        return IB
    v7_text = getattr(IB, "V7_SHARED_MODULE_TEXT", None) or IB.shared_module_text
    v7_validate = getattr(IB, "V7_VALIDATE_TOOLS", None) or IB.validate_tools

    def shared_module_text(base_text, meta, tools_src, geo_src=None, runtime_src=None):
        """The v7.3 shared_skills.py: v7's text with the v7.3 block embedded (v7_3_bank.embed73)."""
        return embed73(v7_text(base_text, meta, tools_src, geo_src, runtime_src))

    def validate_tools(source, kind, python=None, skills_path=None, timeout=None):
        return _validate(IB, source, kind, python, skills_path, timeout or IB.VALIDATE_TIMEOUT_S)

    validate_tools.__doc__ = v7_validate.__doc__
    IB.V7_SHARED_MODULE_TEXT, IB.V7_VALIDATE_TOOLS = v7_text, v7_validate
    IB.MAX_TOOLS_CHARS = MAX_TOOLS_CHARS
    IB.shared_module_text, IB.validate_tools = shared_module_text, validate_tools
    IB.V72_BANK = getattr(IB, "V72_BANK", None) or sha256_text(B72.ext_source())
    IB.V73_BANK = ext_sha256()
    return IB


def _validate(IB, source, kind, python, skills_path, timeout):
    """v7_interactive_bank.validate_tools with the child run through this file."""
    probs = IB.tools_problems(source)
    if probs:
        return {"ok": False, "problems": probs, "load_error": None, "functions": {}, "agent_functions": {}}
    got = IB.extract_tools(source)
    req = {"source": source, "kind": kind, "skills_path": skills_path or IB.V5.default_skills_path(),
           "here": str(IB.HERE), "bank": str(Path(IB.__file__).resolve()),
           "exts": {n: str(p) for n, p in ext_paths().items()},
           "functions": [{"name": f["name"], "code": f["code"]} for f in got["functions"]],
           "agent_functions": [{"name": f["name"], "code": f["code"], "example": f["example"]}
                               for f in got["agent_functions"]]}
    env = {k: v for k, v in os.environ.items() if k not in (IB.V5.ENV_PATH, IB.V5.ENV_SHA)}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="v73bank_") as tmp:
        try:
            cmd = [python or sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--validate-tools"]
            p = subprocess.run(cmd, input=json.dumps(req), capture_output=True, text=True, timeout=timeout, cwd=tmp,
                               env=env, preexec_fn=IB._limits)
        except subprocess.TimeoutExpired:
            return {"ok": False, "problems": [f"validation timed out after {timeout} s"], "load_error": None,
                    "functions": {}, "agent_functions": {}}
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        tail = (p.stderr.strip().splitlines() or ["no output"])[-1]
        return {"ok": False, "problems": [f"validation exited {p.returncode}: {tail[:300]}"], "load_error": None,
                "functions": {}, "agent_functions": {}}
    res = json.loads(lines[-1])
    res["rejected"] = got["rejected"]
    return res


def _child():
    """The validation child: the frozen bank's _child with the four modules installed on its geo / runtime right after
    they load (before agent_tools.py runs)."""
    data = sys.stdin.read()
    req = json.loads(data)
    IB = _load_path("v7_interactive_bank", req["bank"])
    ext = {n: _load_path(n, p) for n, p in req["exts"].items()}
    load, mods = IB._load_file_module, {}

    def load_and_install(name, path, extra=None):
        mod = load(name, path, extra)
        mods[name] = mod
        if name == "v7_runtime_check":
            ext["v7_3_runtime_ext"].install(mods["v7_geo_check"], mod, v72=ext["v7_2_runtime_ext"],
                                            inhand=ext["v7_3_inhand_geometry"], micro=ext["v7_3_micro_search"])
        return mod

    IB._load_file_module = load_and_install
    sys.stdin = io.StringIO(data)
    IB._child()


API_ADDENDUM_V73 = B72.API_ADDENDUM + """

V7.3 RUNTIME ADDITIONS (on ctx and in shared_skills.geo; generic for every task and embodiment; everything above stays):
  ctx.perceive_roi(roi, prompt, choices=None, camera="auto", pad_m=0.06), also geo.perceive_roi(ctx, ...) (plain, no
  actions) -> {"ok": True, "value", "raw", "source", "camera", "box_px", "cached"} or {"ok": False, "reason", ...}: one
  vision question about a small region, asked on the camera image with the region boxed beside a zoomed crop of it.
  roi is a 3D point [x, y, z], a 3D box {"center", "size"} or {"lo", "hi"} (meters, padded by pad_m on every side), an
  obb_3d result, or a 2D box {"box": [u0, v0, u1, v1], "camera": name} (pixels or 0..1). camera "auto" takes the camera
  that sees the padded region whole and largest (a wrist camera near it on a near tie; a view whose depth disagrees,
  i.e. occluded, last). With choices, value is one of them. The same question in the same stage is answered from a
  cache ("cached": True). Each call counts against the episode's vision budget like ctx.vision.ask_vlm. A miss is ok
  False with a reason ("offline_mode", "roi_not_in_view", "budget_exhausted", "unavailable", "no_choice", ...), never
  an exception. Read fine-grained symbols (small digits, text, markings, the state of a small part) with
  ctx.perceive_roi on their region before acting on them, not from the whole camera frame.
  ctx.finish_or_yield(ok, reason="", summary=None) (a generator): end main() with
      return (yield from ctx.finish_or_yield(ok=..., reason=..., summary=...))
  instead of an unconditional hold loop: ok is whether the program believes the goal is reached, reason a short why,
  summary a small dict of what it measured. Under supervision it returns at once and the supervisor sees the claim (ok
  True: it verifies the goal; ok False: it repairs from the reported stage); without supervision it holds out the
  remaining steps and returns the recorded outcome.
  ctx.commit_gate(checks, label=None) -> bool, also geo.commit_ok(*checks): False when any check failed (a dict with a
  falsy "ok", False or None), with the reason logged. Gate every irreversible action (a release, a press, a drop, an
  insertion) on the perception and grasp results it depends on; when the gate is False, do not commit: return
  (yield from ctx.finish_or_yield(ok=False, reason=...)) or repair first.
  ctx.ik_cone_reach(fingertip_xyz, arm=None, angles=None, d_tip_in_ee=(0, 0, 0), cone_deg=(15, 30, 45),
  yaw_flips_deg=(0, 45, -45, 90, -90), axisymmetric=True, allow_arm_switch=True, max_tries=12, note="") (a
  generator), also geo.ik_cone_reach(ctx, ...) (= geo.reach_contact) -> {"ok", "arm", "xyz", "angles", "delta",
  "tries", "cached", "switched", "outcome", "log"}: reaches a contact point when the plain pose is refused: the nominal
  pose (the given angles, else the arm's current ones) first, then wrist orientations in widening cones around it that
  keep the fingertip on the point (d_tip_in_ee: the fingertip's offset in the EE frame; tilts before turns about the
  approach axis, turns only when axisymmetric), and on a two-arm robot near the midline the other arm once. No
  identical command is sent twice, and an orientation that worked is reused for nearby points in the episode. When a
  move's outcome is "unreachable", reach that contact with ctx.ik_cone_reach instead of retrying the identical pose.
  geo.micro_search(ctx, target_xyz, axis, arm=None, sigma_m=0.003, step_m=0.002, tol_m=0.002, extra=None,
  max_probes=24, ...) (a generator) -> {"ok", "kind", "reason", "probes", "moves", "xyz", "offset", "variant",
  "trace"}: a guarded approach along axis that repairs a failed arrival by its kind (unreachable: re-oriented
  candidates; a lateral miss: re-aimed by the residual; blocked early: a small retract-and-probe spiral).
  ctx.measure_inhand(arm=None, cam=None, wiggle_m=0.02, min_points=20, grasp_center_ee=(0, 0, 0)) (a generator), also
  geo.measure_inhand(ctx, ...) -> {"ok", "reason", "pose" (4x4 object-in-EE), "tip_ee", "axis_ee", "length_m",
  "elongation", "n_carried", "n_valid", "moved_m", "cam", "arm"}: after a grasp, lifts by wiggle_m and measures where
  the held object actually sits in the gripper from the depth points that moved with it (needs a camera with depth;
  cam None: the arm's wrist camera when it has depth). Plan a handover, insertion or placement from tip_ee / axis_ee
  instead of assuming the object sits at the commanded grasp point.
  geo.inhand (ee_T(ctx, arm=None), camera_from_ctx, depth_m, carried_points, inhand_pose, handover_plan, fit_velocity,
  intercept, ...) and geo.micro (ik_cone_candidates, RegionCache, classify_outcome, BudgetArbiter, CommitGate, ...) are
  the modules behind these."""


# ---- selftest (stdlib; the numpy part runs the real shared_skills.py and the validation child) ----
TOOLS73 = '''"""probe tools"""
EXPORT_AGENT_SKILLS = {"gate_then_finish": "commit gate, then finish"}
AGENT_SKILL_EXAMPLES = {"gate_then_finish": {"flag": True}}


def _probe(g=geo.perceive_roi, r=geo.ik_cone_reach, m=geo.measure_inhand):
    return g, r, m


def gate_then_finish(ctx, flag):
    ok = ctx.commit_gate([{"ok": flag}], label="probe")
    yield from ctx.hold(2, note="probe hold")
    return (yield from ctx.finish_or_yield(ok=ok, reason="probe", summary={"flag": flag}))
'''
STUB72 = '''EXT_VERSION = "v7_2_runtime_ext stub"


def install(geo, rt):
    geo.V72_EXT = rt.V72_EXT = EXT_VERSION
'''
META_PROBE = {"task": "probe_task", "model": "m", "bank_sha256": None, "functions": [], "notes": [],
              "source_shown": []}


class _CompatV71Bank:
    @staticmethod
    def embed(text):
        src = "EXT_VERSION = 'v7_1_stub'\ndef install(g, r): pass\n"
        head = {"ext_sha256": sha256_text(src), "max_tools_chars": 80000}
        t = text.replace(LIB_ANCHOR, f"{B72.V71_META_MARK}{head!r}{B72.V71_SRC_MARK}{src!r}" + LIB_ANCHOR, 1)
        return t.replace(LOAD_ANCHOR, LOAD_ANCHOR + B72.V71_INSTALL_LINES, 1)


def _load_frozen():
    ib_path = HERE / "interactive_bank.py"
    os.environ.setdefault("XHV7_V5_BANK", str(HERE / "base_bank.py"))
    if not ib_path.is_file():
        return None
    return (lambda: _load_path("v7_interactive_bank_for_v73_test", ib_path, False), _CompatV71Bank)


def _raises(fn, *a, exc=ValueError):
    try:
        fn(*a)
    except exc:
        return True
    except Exception:   # noqa: BLE001 - the wrong exception type is a failure
        return False
    return False


def selftest():
    import types
    n, bad = [0], []

    def check(name, cond, info=None):
        n[0] += 1
        if not cond:
            bad.append(name)
            print("FAIL", name, "" if info is None else str(info)[:300])

    frozen = _load_frozen()
    if frozen is None:
        print("skip: v7_3_bank selftest (the frozen xhv7_shared / xhv7_1_shared banks are not next to this directory)")
        print("0 checks, 0 failed")
        return 0
    new_ib, B71 = frozen
    IB = new_ib()
    src = ext_sources()
    t7 = IB.shared_module_text("", META_PROBE, TOOLS73)
    t73 = embed73(t7)
    i_meta, i_src, i_inst = t73.find(META_MARK), t73.find(SRC_MARK), t73.find(INSTALL_LINES73)
    check("embed73: block and install lines once each, block before _LIB_SOURCES, install after v7 and before lib / "
          "tools", t73.count(META_MARK) == t73.count(SRC_MARK) == t73.count(INSTALL_LINES73) == 1 and
          0 < i_meta < i_src < t73.find(LIB_ANCHOR) < t73.find("\nv7 = _v7_module(") < i_inst <
          t73.find("\nlib = _types.SimpleNamespace()") < t73.find("exec(_v7_compile(_TOOLS_SRC"))
    check("embed73: the v7.3 text is v7's plus exactly the embedded lines (deterministic)", t73 == embed73(t7) and
          t73.replace(INSTALL_LINES73, "", 1).replace(t73[i_meta:t73.find(LIB_ANCHOR)], "", 1) == t7)
    head, got = embedded73(t73)
    check("V7_3_META: ext sha over the four sources in order, per-source shas, the tools limit, the ext version",
          got == src and tuple(got) == EXT_NAMES and head["ext_sha256"] == ext_sha256() ==
          sha256_text("".join(src[k] for k in EXT_NAMES)) and head["max_tools_chars"] == 120000 and
          head["sources"] == {k: sha256_text(v) for k, v in src.items()} and
          head["ext_version"] == "v7_3_runtime_ext 1" and src["v7_2_runtime_ext"] == B72.ext_source(), head)
    t72, t71 = B72.embed(t7), B71.embed(t7)
    check("strip_v72 inverts v7_2_bank.embed exactly", has_v72(t72) and strip_v72(t72) == t7)
    check("ensure_ext73: v7, v7.1 and v7.2 texts give the same v7.3 text; a v7.3 text is kept (idempotent)",
          ensure_ext73(t7) == ensure_ext73(t71) == ensure_ext73(t72) == t73 and ensure_ext73(t73) is t73 and
          ensure_ext73(ensure_ext73(t72)) == t73)
    i72 = t72.find(B72.SRC_MARK)
    bad72 = {"an extra assignment": t72.replace(B72.SRC_MARK, "\nX = 1" + B72.SRC_MARK, 1),
             "install lines missing": t72.replace(B72.INSTALL_LINES, "", 1),
             "install lines twice": t72.replace(B72.INSTALL_LINES, B72.INSTALL_LINES * 2, 1),
             "a second v7.2 block": t72[:i72] + t72[t72.find(B72.META_MARK):i72] + t72[i72:],
             "a v7.3 text": t73, "a v7 text": t7}
    res = {k: _raises(strip_v72, v) for k, v in bad72.items()}
    check("strip_v72 refuses tampered v7.2 texts, a v7.3 one and a v7 one", all(res.values()), res)
    i73 = t73.find(SRC_MARK)
    worse = {"tampered v7.2": bad72["an extra assignment"],
             "v7.1 and v7.2 blocks": B72.embed(t7).replace(LIB_ANCHOR, t71[t71.find(B72.V71_META_MARK):
                                                                            t71.find(LIB_ANCHOR)] + LIB_ANCHOR, 1),
             "v7.3 plus a v7.2 block": t73.replace(LIB_ANCHOR, t72[t72.find(B72.META_MARK):t72.find(LIB_ANCHOR)] +
                                                   LIB_ANCHOR, 1),
             "a foreign V7_9_META block": t73.replace(META_MARK, "\nV7_9_META = {}" + META_MARK, 1),
             "an edited embedded source": t73[:i73] + t73[i73:].replace("HOLD_CHUNK = 250", "HOLD_CHUNK = 25", 1),
             "v7.3 install lines missing": t73.replace(INSTALL_LINES73, "", 1),
             "a second v7.3 block": t73[:i73] + t73[t73.find(META_MARK):i73] + t73[i73:]}
    res = {k: _raises(ensure_ext73, v) for k, v in worse.items()}
    check("ensure_ext73 refuses two blocks, a foreign block, a tampered v7.2 or v7.3 block", all(res.values()), res)
    check("embed73 refuses a text without the anchors or with any block", _raises(embed73, "x = 1\n") and
          _raises(embed73, t7 + t7) and all(_raises(embed73, t) for t in (t71, t72, t73)))
    # install on a fresh bank module, with and without v7_2_bank's install first
    fns = None
    for first72 in (False, True):
        IBx = new_ib()
        if first72:
            B72.install(IBx)
        install(IBx)
        ok = (IBx.MAX_TOOLS_CHARS == 120000 and IBx.V73_BANK == ext_sha256() and IBx.V72_BANK and
              IBx.shared_module_text("", META_PROBE, TOOLS73) == t73 and
              IBx.V7_SHARED_MODULE_TEXT("", META_PROBE, TOOLS73) == t7 and callable(IBx.V7_VALIDATE_TOOLS) and
              IBx.V7_VALIDATE_TOOLS.__module__ != __name__)
        fns = (IBx.shared_module_text, IBx.validate_tools)
        B72.install(IBx)
        check(f"install ({'after' if first72 else 'without'} v7_2_bank.install): v7.3 text, tools limit, v7's "
              "functions kept; idempotent; a later v7_2_bank.install is a no-op", ok and install(IBx) is IBx and
              (IBx.shared_module_text, IBx.validate_tools) == fns)
    check("tools limit 120000 on the patched module", not IBx.tools_problems(TOOLS73 + "#" + "x" * 90000) and
          IBx.tools_problems(TOOLS73 + "#" + "x" * 130000))
    # e2e without numpy: the install lines run on stub geo / runtime with v7's own _v7_module
    loader = IB._V7_LOADER
    ns = {"_V6_BASE": "", "__name__": "shared_skills_probe"}
    exec(compile(loader[:loader.index("\ngeo = _v7_module(")], "<v7_loader_head>", "exec"), ns)
    for k in EXT_NAMES:
        compile(src[k], f"<{k}>", "exec")

    class Ctx:
        kind, arms = "mock", ("left",)

        def __init__(self):
            self._stage, self.left, self.holds = None, 300, []

        def remaining_steps(self):
            return self.left

        def hold(self, steps, note=""):
            self.holds.append((steps, note))
            self.left -= steps
            yield {"control": "hold", "steps": steps}

    geo, rt = types.ModuleType("geo_probe"), types.ModuleType("v7_probe")
    rt.Ctx, rt.SkillProgram = Ctx, type("SkillProgram", (), {})
    ns.update(geo=geo, v7=rt, _V73_EXT_SRCS=dict(got, v7_2_runtime_ext=STUB72))
    exec(compile(INSTALL_LINES73, "<v7_3 install lines>", "exec"), ns)
    c = Ctx()
    gen, steps = c.finish_or_yield(ok=c.commit_gate([{"ok": True}, None], label="x"), reason="r"), 0
    try:
        while True:
            next(gen)
            steps += 1
    except StopIteration as e:
        out = e.value
    check("e2e (stub v7.2): the install lines build the modules and install v7.3 on geo / Ctx",
          geo.V73_EXT == rt.V73_EXT == "v7_3_runtime_ext 1" and rt.V72_EXT == "v7_2_runtime_ext stub" and
          ns["v7_3"].__name__ == "shared_skills.v7_3" and ns["v7_3_micro"].__file__ == "<shared_skills.v7_3_micro>" and
          geo.micro_search is ns["v7_3_micro"].micro_search and geo.inhand is ns["v7_3_inhand"] and
          geo.reach_contact is geo.ik_cone_reach and all(hasattr(Ctx, m) for m in (
              "perceive_roi", "finish_or_yield", "commit_gate", "ik_cone_reach", "measure_inhand")) and
          "shared_skills.v7_3" not in sys.modules)
    check("e2e (stub v7.2): commit_gate False on a None check; unsupervised finish_or_yield holds out the steps",
          out["ok"] is False and c.left <= 0 and steps == len(c.holds) >= 2 and all(s <= 250 for s, _ in c.holds),
          (out, c.holds))
    names = ("ee_T", "camera_from_ctx", "depth_m", "carried_points", "inhand_pose", "handover_plan", "fit_velocity",
             "intercept")
    check("API_ADDENDUM_V73 names only what the embedded modules have", all(
        hasattr(ns["v7_3_inhand"], k) for k in names) and all(hasattr(ns["v7_3_micro"], k) for k in (
            "ik_cone_candidates", "RegionCache", "classify_outcome", "BudgetArbiter", "CommitGate")))
    if importlib.util.find_spec("numpy") is None:
        print("skip: v7_3_bank numpy part (the real shared_skills.py load and the v7.3 validation child)")
    else:
        _numpy_part(check, new_ib, t73)
    check("API_ADDENDUM_V73: v7.2's addendum first, then every v7.3 addition and the guidance",
          API_ADDENDUM_V73.startswith(B72.API_ADDENDUM) and all(s in API_ADDENDUM_V73 for s in (
              "V7.3 RUNTIME ADDITIONS", "ctx.perceive_roi(", "ctx.finish_or_yield(", "ctx.commit_gate(",
              "geo.commit_ok(", "ctx.ik_cone_reach(", "geo.reach_contact", "geo.micro_search(", "ctx.measure_inhand(",
              "return (yield from ctx.finish_or_yield(ok=..., reason=..., summary=...))", "unconditional hold loop",
              '"unreachable"', "fine-grained symbols")))
    core_p = HERE.parent / "xhv5_clean_rd" / "v5c_core.py"
    if core_p.is_file():
        core = _load_path("v5c_core_for_v73_bank", core_p, False)
        for bench in ("rd", "rc"):
            hits = [h for t in (API_ADDENDUM_V73, *src.values()) for h in core.banned_hits(t, bench)[0]]
            check(f"API_ADDENDUM_V73 and the embedded sources pass banned_hits ({bench})", not hits, hits)
    else:
        print("skip: banned_hits (xhv5_clean_rd/v5c_core.py not found)")
    print(f"{n[0]} checks, {len(bad)} failed")
    return 1 if bad else 0


def _numpy_part(check, new_ib, t73):
    """The real v7.3 shared_skills.py loads (geo, v7 and the four modules), and the v7.3 validation child dry-runs an
    agent skill that uses the v7.3 additions, which v7's child refuses."""
    IB = install(new_ib())
    saved = sys.modules.get("shared_skills")
    try:
        with tempfile.TemporaryDirectory(prefix="v73bank_test_") as tmp:
            p = Path(tmp) / "shared_skills.py"
            mod = IB.V5.load_shared_skills(p, IB.write_shared_module(p, IB.shared_module_text("", META_PROBE,
                                                                                               TOOLS73)))
    finally:
        if saved is None:
            sys.modules.pop("shared_skills", None)
        else:
            sys.modules["shared_skills"] = saved
    check("numpy: the v7.3 shared_skills.py loads with its tools; geo / v7 carry v7.2 and v7.3",
          mod.TOOLS_ERROR is None and mod.tools is not None and mod.V7_3_META == embedded73(t73)[0] and
          mod.geo.V72_EXT and mod.geo.V73_EXT == "v7_3_runtime_ext 1" and mod.v7.V73_EXT and
          hasattr(mod.v7.Ctx, "obb_3d") and hasattr(mod.v7.Ctx, "finish_or_yield") and
          not hasattr(mod, "V7_2_META"), mod.TOOLS_ERROR)
    v, v7v = IB.validate_tools(TOOLS73, "rd"), IB.V7_VALIDATE_TOOLS(TOOLS73, "rd")
    vc = IB.validate_tools(TOOLS73, "rc")
    a, c = ((x.get("agent_functions") or {}).get("gate_then_finish", {}) for x in (v, vc))
    check("numpy: the v7.3 child dry-runs a skill using commit_gate / finish_or_yield (rd and rc); v7's child refuses "
          "the tools", v.get("ok") and a.get("ok") is True and vc.get("ok") and c.get("ok") is True and
          not v7v.get("ok") and "AttributeError" in str(v7v.get("load_error")), (v, vc, v7v.get("load_error")))
    v = IB.validate_tools(TOOLS73 + "#" + "x" * 130000, "rd")
    check("numpy: v7.3 validation applies the 120000 limit first", not v["ok"] and
          any("120000" in p for p in v["problems"]))


if __name__ == "__main__" and sys.argv[1:] == ["--validate-tools"]:
    _child()
elif __name__ == "__main__":
    sys.exit(selftest())
