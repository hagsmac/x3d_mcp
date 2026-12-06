"""MJCF screening: one document for every parser, linear classification, size limits before compiling.

Each test is the attack that got through the first version of the screen (found by the automated review of the bridge PR)."""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

mujoco = pytest.importorskip("mujoco")

from mujoco_bridge.safety import UnsafeInput, canonical_mjcf, parse_xml, screen_mjcf  # noqa: E402
from mujoco_bridge.snapshot import compile_mjcf  # noqa: E402
from tools.bridge_tools import _is_mjcf  # noqa: E402

OK = '<mujoco><worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>'
DTD = "<!DOCTYPE mujoco [<!ENTITY x SYSTEM 'file:///etc/passwd'>]>"


# ---- 1. one document for both parsers --------------------------------------------------------------------------------
def test_utf16_document_with_a_dtd_is_refused():
    """lxml honours UTF-16; the DTD probe decoded the same bytes as UTF-8 and saw nothing."""
    doc = ("<?xml version='1.0' encoding='UTF-16'?>" + DTD + "<mujoco/>").encode("utf-16")
    with pytest.raises(UnsafeInput):
        parse_xml(doc, "MJCF")


def test_a_declaration_naming_another_encoding_is_refused():
    for enc in ("ISO-8859-1", "UTF-16", "Shift_JIS"):
        with pytest.raises(UnsafeInput):
            parse_xml(f"<?xml version='1.0' encoding='{enc}'?>{OK}", "MJCF")
    assert parse_xml(f"<?xml version='1.0' encoding='UTF-8'?>{OK}", "MJCF").tag == "mujoco"


def test_non_utf8_bytes_are_refused():
    with pytest.raises(UnsafeInput):
        parse_xml(b"<mujoco>\xff\xfe</mujoco>", "MJCF")


def test_mujoco_is_given_the_screened_tree_not_the_text_sent():
    sent = f"<?xml version='1.0' encoding='UTF-8'?><!-- a comment --><?pi data?>{OK}"
    canon = canonical_mjcf(screen_mjcf(sent))
    assert "<?xml" not in canon and "<?pi" not in canon and canon.startswith("<mujoco")
    assert compile_mjcf(sent).ngeom == 1


# ---- 2. linear classification ----------------------------------------------------------------------------------------
def test_is_mjcf_agrees_on_ordinary_input():
    assert _is_mjcf(OK) and _is_mjcf("  <?xml version='1.0'?>\n<!-- a -->\n<!-- b -->\n" + OK)
    assert not _is_mjcf("<X3D/>") and not _is_mjcf("<mujocoish/>") and not _is_mjcf("<!-- never closed <mujoco>")


def test_is_mjcf_is_linear_on_a_wall_of_comments():
    t0 = time.perf_counter()
    for doc in ("<!-- a -->" * 40_000 + "x", "<!--" * 100_000, "<!-- " * 50_000 + "-->" + "<!--" * 50_000):
        assert not _is_mjcf(doc)
    assert time.perf_counter() - t0 < 2.0


# ---- 3. limits before compiling --------------------------------------------------------------------------------------
@pytest.mark.parametrize("snippet", [
    '<worldbody><replicate count="100000" offset="1 0 0"><body><geom size="0.1"/></body></replicate></worldbody>',
    '<worldbody><replicate count="40"><replicate count="40"><replicate count="40"><body><geom size="0.1"/></body></replicate></replicate></replicate></worldbody>',
    '<worldbody><flexcomp name="f" type="grid" count="1000 1000 1" spacing="0.1 0.1 0.1" radius="0.01"/></worldbody>',
    '<asset><hfield name="h" nrow="100000" ncol="100000" size="1 1 1 0.1"/></asset>',
    '<asset><texture name="t" type="2d" builtin="checker" width="100000" height="100000" rgb1="1 1 1" rgb2="0 0 0"/></asset>',
    '<asset><texture name="t" type="cube" builtin="flat" width="100000" rgb1="1 1 1"/></asset>',
    '<asset><texture name="t" type="skybox" builtin="gradient" width="3000" rgb1="1 1 1" rgb2="0 0 0"/></asset>',
    '<asset><texture name="t" type="2d" builtin="checker" width="100000" rgb1="1 1 1" rgb2="0 0 0"/></asset>',
    '<worldbody><flexcomp name="f" type="grid" spacing="0.1 0.1 0.1" radius="0.01"/></worldbody>',
    '<worldbody><composite type="particle"/></worldbody>',
    '<asset><texture name="t" builtin="flat" width="3000" rgb1="1 1 1"/></asset>',
    '<asset>' + '<texture name="t%d" type="2d" builtin="flat" width="1500" height="1500" rgb1="1 1 1"/>' * 0 + ''.join('<texture name="t%d" type="2d" builtin="flat" width="1400" height="1400" rgb1="1 1 1"/>' % i for i in range(5)) + '</asset>',
    '<worldbody><composite type="particle" count="2 1 1" vertex="' + ' '.join('0 0 0' for _ in range(500)) + '"/></worldbody>',
    '<size memory="64G"/>',
    '<size nuserdata="999999999"/>',
])
def test_expensive_models_are_refused_before_compiling(snippet):
    t0 = time.perf_counter()
    with pytest.raises(UnsafeInput):
        compile_mjcf(f"<mujoco>{snippet}</mujoco>")
    assert time.perf_counter() - t0 < 2.0     # refused by the screen, not by running out of time or memory


def test_a_small_replicate_still_compiles():
    m = compile_mjcf('<mujoco><worldbody><replicate count="5" offset="1 0 0"><body><geom size="0.1"/></body></replicate></worldbody></mujoco>')
    assert m.ngeom == 5


def test_a_direct_flexcomp_is_counted_by_its_points():
    pts = " ".join("0 0 0" for _ in range(500))
    with pytest.raises(UnsafeInput):
        compile_mjcf(f'<mujoco><worldbody><flexcomp name="f" type="direct" dim="1" point="{pts}"/></worldbody></mujoco>')
