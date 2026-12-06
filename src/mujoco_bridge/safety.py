"""Untrusted-input handling shared by the bridge tools (THREAT-MODEL.md in the bridge repo).

Rules: refuse DTDs and entities before parsing; parse with entity resolution,
network and DTD loading off; cap sizes; refuse MJCF features that read files
or load native code; inflate ZIP members with a hard byte cap regardless of
what their headers claim.
"""

from __future__ import annotations

import re
import zipfile
import zlib
from io import BytesIO

from lxml import etree

MAX_XML_BYTES = 2_000_000
MAX_PACKAGE_BYTES = 2_000_000
MAX_MEMBER_BYTES = 5_000_000
MAX_TOTAL_BYTES = 12_000_000
MAX_BODIES = 200
MAX_GEOMS = 1_000
MAX_MESH_VERTICES = 50_000
MAX_NAME = 64

_DTD = re.compile(r"<!DOCTYPE|<!ENTITY", re.I)


class UnsafeInput(ValueError):
    """Raised when input is refused for safety reasons (message is safe to show)."""


def _parser() -> etree.XMLParser:
    return etree.XMLParser(
        resolve_entities=False, no_network=True, load_dtd=False, dtd_validation=False,
        huge_tree=False, remove_comments=False, remove_pis=True,
    )


_DECL = re.compile(r"""\A\s*<\?xml[^>]*?encoding\s*=\s*["']([^"']+)["']""", re.I)


def parse_xml(text: str | bytes, label: str = "XML") -> etree._Element:
    """Parse untrusted XML: size cap, DTD/entity refusal before parsing, hardened lxml parser.

    One document for every parser: the screening below runs on exactly the characters lxml parses. Input must be UTF-8
    (a UTF-16 document or a declaration naming another encoding would be read one way by this screen and another by the
    next parser; a UTF-16 DTD would not even match the DTD probe), and the bridge hands MuJoCo the re-serialised tree
    (canonical_mjcf), not the text it was sent."""
    if isinstance(text, bytes):
        if len(text) > MAX_XML_BYTES:
            raise UnsafeInput(f"{label} exceeds {MAX_XML_BYTES} bytes")
        try:
            probe = text.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnsafeInput(f"{label} must be UTF-8 text") from exc
    else:
        if len(text.encode("utf-8", errors="surrogatepass")) > MAX_XML_BYTES:
            raise UnsafeInput(f"{label} exceeds {MAX_XML_BYTES} bytes")
        probe = text
    if probe.startswith("\ufeff"):
        probe = probe[1:]
    decl = _DECL.match(probe)
    if decl and decl.group(1).lower().replace("_", "-") not in ("utf-8", "utf8", "us-ascii", "ascii"):
        raise UnsafeInput(f"{label}: only UTF-8 is accepted (the declaration says {decl.group(1)[:20]!r})")
    if _DTD.search(probe):
        raise UnsafeInput(f"{label}: DTD/entity declarations are refused")
    try:
        data = probe.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise UnsafeInput(f"{label} is not valid text") from exc
    try:
        return etree.fromstring(data, _parser())
    except etree.XMLSyntaxError as exc:
        raise UnsafeInput(f"{label} is not well-formed: {exc}") from exc


# MJCF features that read files, pull in other documents, or load native code.
_MJCF_FORBIDDEN_TAGS = {"include", "plugin", "extension", "instance", "model"}
_MJCF_FILE_ATTRS = {"file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback",
                    "meshdir", "texturedir", "assetdir", "content_type"}


MAX_ELEMENTS = 20_000
MAX_HFIELD_CELLS = 250_000          # nrow * ncol
MAX_TEXTURE_PIXELS = 4_000_000      # all faces counted
MAX_TEXTURE_SIDE = 4_096
MAX_TEXTURE_TOTAL = 8_000_000       # all textures together
MAX_ARENA_BYTES = 256 * 1024 * 1024  # <size memory=...>
MAX_USERDATA = 100_000
_SIZE_CAPS = {"njmax": 100_000, "nconmax": 100_000, "nstack": 10_000_000, "nuserdata": MAX_USERDATA, "nkey": 1_000,
              "nuser_body": 100, "nuser_jnt": 100, "nuser_geom": 100, "nuser_site": 100, "nuser_cam": 100,
              "nuser_tendon": 100, "nuser_actuator": 100, "nuser_sensor": 100}


def _ints(el, attr: str, default: int = 1) -> int:
    """The product of a space-separated integer attribute (count="3 4 5" -> 60); anything else is refused."""
    raw = el.get(attr)
    if raw is None:
        return default
    try:
        vals = [int(v) for v in raw.split()]
    except ValueError as exc:
        raise UnsafeInput(f"MJCF <{el.tag}> {attr}={raw[:30]!r} is not a list of integers") from exc
    if not vals or any(v < 0 for v in vals):
        raise UnsafeInput(f"MJCF <{el.tag}> {attr}={raw[:30]!r} is not a list of counts")
    out = 1
    for v in vals:
        out *= v
    return out


def _texture_pixels(el) -> int:
    """Pixels MuJoCo would allocate for a <texture>: a cube or skybox is six faces of width x width (height is not
    its size); anything else is width x height, and a side that is missing counts as the other one, never as 0."""
    w, h = _ints(el, "width", 0), _ints(el, "height", 0)
    if max(w, h) > MAX_TEXTURE_SIDE:
        raise UnsafeInput(f"MJCF <texture> side exceeds {MAX_TEXTURE_SIDE} pixels")
    w, h = w or h, h or w
    # MuJoCo's default texture type is "cube" (not "2d"), so a texture that does not say is sized as six faces
    return w * h if el.get("type", "cube") == "2d" else 6 * w * w


def _instances(el) -> int:
    """How many bodies a <composite> or <flexcomp> adds. Its size must be stated: from count (a product), or for a
    direct flexcomp from the points listed. A missing count is refused, not assumed to be 1."""
    if el.tag == "flexcomp" and el.get("type") == "direct":
        pts = el.get("point")
        if pts is None:
            raise UnsafeInput("MJCF <flexcomp type=direct> without point= is refused")
        return max(1, len(pts.split()) // 3)
    if "count" not in el.attrib:
        raise UnsafeInput(f"MJCF <{el.tag}> without an explicit count= is refused (its size must be stated)")
    listed = max(len(el.get(a, "").split()) // 3 for a in ("vertex", "point"))   # coordinates listed outright also make bodies
    return max(1, _ints(el, "count"), listed)


def _mem_bytes(raw: str) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([KMGT]?)\s*", raw, re.I)
    if not m:
        raise UnsafeInput(f"MJCF <size> memory={raw[:30]!r} is not a size")
    return int(m.group(1)) * {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}[m.group(2).upper()]


def check_before_compile(root: etree._Element) -> None:
    """Refuse what would be expensive to compile, from the parsed tree and before MuJoCo sees it. check_model_size still
    applies the exact counts afterwards; these are estimates that expand <replicate>, <composite> and <flexcomp> through
    every nesting level (a product, not a sum), and cap the allocations a few attributes ask for."""
    if sum(1 for _ in root.iter()) > MAX_ELEMENTS:
        raise UnsafeInput(f"MJCF has more than {MAX_ELEMENTS} elements")
    bodies = geoms = pixels = 0

    def walk(el, mult: int) -> None:
        nonlocal bodies, geoms, pixels
        for ch in el:
            if not isinstance(ch.tag, str):
                continue
            m = mult
            if ch.tag == "replicate":
                m = mult * _ints(ch, "count")
            elif ch.tag in ("composite", "flexcomp"):
                n = mult * _instances(ch)
                bodies += n
                geoms += n
            elif ch.tag == "body":
                bodies += mult
            elif ch.tag == "geom":
                geoms += mult
            elif ch.tag == "hfield":
                if _ints(ch, "nrow", 0) * _ints(ch, "ncol", 0) > MAX_HFIELD_CELLS:
                    raise UnsafeInput(f"MJCF <hfield> nrow x ncol exceeds {MAX_HFIELD_CELLS} cells")
            elif ch.tag == "texture":
                n = _texture_pixels(ch)
                pixels += n
                if n > MAX_TEXTURE_PIXELS or pixels > MAX_TEXTURE_TOTAL:
                    raise UnsafeInput(f"MJCF textures exceed {MAX_TEXTURE_PIXELS} pixels each or {MAX_TEXTURE_TOTAL} in all (cube and skybox: six faces)")
            elif ch.tag == "size":
                if "memory" in ch.attrib and _mem_bytes(ch.get("memory")) > MAX_ARENA_BYTES:
                    raise UnsafeInput(f"MJCF <size> memory exceeds {MAX_ARENA_BYTES} bytes")
                for k, cap in _SIZE_CAPS.items():
                    if k in ch.attrib and _ints(ch, k, 0) > cap:
                        raise UnsafeInput(f"MJCF <size> {k} exceeds {cap}")
            if bodies > MAX_BODIES or geoms > MAX_GEOMS:
                raise UnsafeInput(f"MJCF expands to more than {MAX_BODIES} bodies or {MAX_GEOMS} geoms "
                                  f"(estimated before compiling, <replicate>/<composite>/<flexcomp> counted as products)")
            walk(ch, m)

    walk(root, 1)


def canonical_mjcf(root: etree._Element) -> str:
    """The screened tree as text: what MuJoCo is given, so it parses exactly what was screened (no declaration,
    no leading comments, no processing instructions, entities already refused)."""
    return etree.tostring(root, encoding="unicode")


def screen_mjcf(xml: str) -> etree._Element:
    """Parse MJCF safely and refuse includes, file references and plugins. Returns the parsed root."""
    root = parse_xml(xml, "MJCF")
    if root.tag != "mujoco":
        raise UnsafeInput("MJCF root element must be <mujoco>")
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if el.tag in _MJCF_FORBIDDEN_TAGS:
            raise UnsafeInput(f"MJCF <{el.tag}> is refused (it reads other files or loads native code)")
        bad = _MJCF_FILE_ATTRS.intersection(el.attrib)
        if bad:
            raise UnsafeInput(f"MJCF attribute {sorted(bad)[0]}= on <{el.tag}> is refused (file access)")
        if "plugin" in el.attrib:
            raise UnsafeInput(f"MJCF plugin reference on <{el.tag}> is refused")
    check_before_compile(root)
    return root


def check_model_size(model) -> None:
    """Limits applied after compilation (counts are exact only once MuJoCo has compiled)."""
    if model.nbody > MAX_BODIES:
        raise UnsafeInput(f"model has {model.nbody} bodies; the limit is {MAX_BODIES}")
    if model.ngeom > MAX_GEOMS:
        raise UnsafeInput(f"model has {model.ngeom} geoms; the limit is {MAX_GEOMS}")
    if model.nmeshvert > MAX_MESH_VERTICES:
        raise UnsafeInput(f"model has {model.nmeshvert} mesh vertices; the limit is {MAX_MESH_VERTICES}")


def bounded_read(z: zipfile.ZipFile, name: str, cap: int = MAX_MEMBER_BYTES) -> bytes:
    """Read one ZIP member, stopping at `cap` bytes of *actual* output (headers are not trusted)."""
    try:
        info = z.getinfo(name)
    except KeyError as exc:
        raise UnsafeInput(f"Missing package member {name}") from exc
    if info.file_size > cap:
        raise UnsafeInput(f"Package member {name} declares {info.file_size} bytes; the limit is {cap}")
    out = bytearray()
    try:
        with z.open(info) as fh:
            # zipfile stops at the declared size and then checks the CRC, so a header that
            # under-declares a member fails as corrupt instead of inflating; the cap is a second guard.
            while chunk := fh.read(65536):
                out += chunk
                if len(out) > cap:
                    raise UnsafeInput(f"Package member {name} inflates past {cap} bytes")
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise UnsafeInput(f"Package member {name} is corrupt or its header lies about its size ({exc})") from exc
    return bytes(out)


def open_package(data: bytes) -> zipfile.ZipFile:
    if len(data) > MAX_PACKAGE_BYTES:
        raise UnsafeInput(f"Experiment package exceeds {MAX_PACKAGE_BYTES} bytes")
    try:
        z = zipfile.ZipFile(BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise UnsafeInput(f"Not a ZIP package: {exc}") from exc
    total = sum(i.file_size for i in z.infolist())
    if total > MAX_TOTAL_BYTES:
        raise UnsafeInput(f"Package declares {total} bytes uncompressed; the limit is {MAX_TOTAL_BYTES}")
    return z


def clip_name(name: str | None) -> str:
    """Names from input go into agent-visible JSON: cap their length."""
    if not name:
        return ""
    return name if len(name) <= MAX_NAME else name[:MAX_NAME] + "…"
