"""Perception (roadmap S7): what can a viewer see from here?

`perceive` asks x3d.wgpu (`x3d-view perceive --json`) which named things are visible from a
viewpoint and how much of the view each covers. A "thing" is the nearest DEF above a drawn Shape or
GaussianSplats cloud, plus the PROTO instance it belongs to and the traits that PROTO claims
(e.g. `{"def": "CrateA", "instance": {"name": "CrateA", "proto": "Crate", "traits": ["x3d:Activatable/1"]}}`).

It is computed from x3d.wgpu's ObjectId render (front-most thing per pixel; splats count where at
least half opaque). The engine's witness (crates/x3d-render/tests/perception.rs) checks it against
CPU ray casting over 1,000 random viewpoints, with controls that must fail.

Needs the x3d.wgpu binary: set X3D_WGPU_VIEW to its path, or put `x3d-view` on PATH. Without it the
tool answers with an error saying so.
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from x3d_utils.source import load_x3d_source

_ENV = "X3D_WGPU_VIEW"


def _binary() -> str | None:
    p = os.environ.get(_ENV, "").strip()
    if p:
        return p if Path(p).is_file() else None
    return shutil.which("x3d-view")


def _vec(v, name: str) -> str:
    if len(v) != 3:
        raise ValueError(f"{name} needs 3 numbers, got {v!r}")
    return ",".join(f"{float(x):g}" for x in v)


def run_perceive(path: str, *, eye=None, target=None, viewpoint=None, width=640, height=360,
                 time=0.0, fov=0.785, timeout=120) -> dict:
    """Call x3d-view perceive on a file and return its JSON as a dict (or {"error": ...})."""
    exe = _binary()
    if not exe:
        return {"error": f"x3d.wgpu's x3d-view was not found: set {_ENV} to its path or put it on PATH"}
    args = [exe, "perceive", path, "--json", "--size", f"{int(width)}x{int(height)}", "--time", str(float(time))]
    if viewpoint is not None:
        args += ["--viewpoint", str(int(viewpoint))]
    if eye is not None:
        args += ["--eye", _vec(eye, "eye"), "--fov", str(float(fov))]
        if target is not None:
            args += ["--target", _vec(target, "target")]
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"error": f"x3d-view perceive took longer than {timeout} s"}
    if out.returncode != 0:
        return {"error": "x3d-view perceive failed", "stderr": out.stderr.strip()[-2000:]}
    line = next((l for l in reversed(out.stdout.splitlines()) if l.startswith("{")), "")
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return {"error": "x3d-view perceive printed no JSON", "stdout": out.stdout[-2000:]}


def register(mcp: FastMCP):

    @mcp.tool()
    def perceive(path: str | None = None, content: str | None = None, blob_id: str | None = None,
                 eye: list[float] | None = None, target: list[float] | None = None,
                 viewpoint: int | None = None, width: int = 640, height: int = 360,
                 time: float = 0.0, fov: float = 0.785) -> str:
        """What is visible from a viewpoint: named things (nearest DEF, PROTO instance and its traits)
        with pixel counts, share of the view, bounding box and centroid, largest first.

        Give the scene as `path` (best: relative urls such as .spz files resolve), `content` or `blob_id`.
        The camera is `eye` + `target` ([x, y, z] each, `fov` in radians), else Viewpoint number
        `viewpoint`, else the scene's first Viewpoint. `time` runs TimeSensors and ROUTEs first (seconds).
        """
        if path and not (content or blob_id):
            p = str(Path(path).expanduser())
            if not Path(p).is_file():
                return json.dumps({"error": f"no such file: {p}"})
            return json.dumps(run_perceive(p, eye=eye, target=target, viewpoint=viewpoint, width=width,
                                           height=height, time=time, fov=fov))
        try:
            xml = load_x3d_source(content, path, blob_id)
        except ValueError as e:
            return json.dumps({"error": str(e)})
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "scene.x3d"
            f.write_text(xml, encoding="utf-8")
            return json.dumps(run_perceive(str(f), eye=eye, target=target, viewpoint=viewpoint,
                                           width=width, height=height, time=time, fov=fov))
