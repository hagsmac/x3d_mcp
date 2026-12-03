"""S7 perceive tool: needs x3d.wgpu's x3d-view (X3D_WGPU_VIEW or PATH); skipped without it."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tools.perceive import _binary, run_perceive  # noqa: E402

pytestmark = pytest.mark.skipif(_binary() is None, reason="x3d-view (x3d.wgpu) not available")

SCENE = """<X3D version='4.0'><Scene>
<ProtoDeclare name='Crate' appinfo='x3d:Activatable/1'><ProtoInterface>
 <field name='activate' type='SFBool' accessType='inputOnly'/></ProtoInterface>
 <ProtoBody><Shape><Appearance><Material/></Appearance><Box size='1 1 1'/></Shape></ProtoBody></ProtoDeclare>
<Transform DEF='Wall' translation='0 0 1'><Shape><Appearance><Material/></Appearance><Box size='3 2 0.2'/></Shape></Transform>
<Transform DEF='Behind' translation='0 0 -1'><Shape><Appearance><Material/></Appearance><Sphere radius='0.5'/></Shape></Transform>
<Transform translation='2.5 0 0'><ProtoInstance DEF='CrateA' name='Crate'/></Transform>
</Scene></X3D>"""


def _scene(tmp_path):
    f = tmp_path / "s.x3d"
    f.write_text(SCENE)
    return str(f)


def test_front_view_sees_wall_and_crate_not_the_hidden_sphere(tmp_path):
    r = run_perceive(_scene(tmp_path), eye=[0.5, 0.3, 8], target=[0.8, 0, 0], width=320, height=180)
    assert "error" not in r, r
    names = {v["def"] for v in r["visible"]}
    assert "Wall" in names and "Behind" not in names
    crate = next(v for v in r["visible"] if v["instance"] and v["instance"]["name"] == "CrateA")
    assert crate["instance"]["proto"] == "Crate" and crate["instance"]["traits"] == ["x3d:Activatable/1"]


def test_from_behind_the_sphere_is_visible(tmp_path):
    r = run_perceive(_scene(tmp_path), eye=[0, 0.5, -7], target=[0, 0, 0], width=320, height=180)
    assert any(v["def"] == "Behind" for v in r["visible"]), r


def test_missing_binary_is_an_error_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("X3D_WGPU_VIEW", str(tmp_path / "nope"))
    r = run_perceive(_scene(tmp_path))
    assert "error" in r and "X3D_WGPU_VIEW" in r["error"]
