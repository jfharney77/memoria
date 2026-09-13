"""Improvement 5: design tokens have one source, extracted from the Reverie prototype.

Checks both directions:
- frontend/index.html uses only tokens (no raw colours, font sizes, radii, font stacks,
  or custom-property definitions of its own), and every token it uses exists;
- every chrome colour, font size and radius in the canonical prototype is a token, so
  a prototype value the app can't express shows up as a failure here.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
HANDOFF = REPO / "design_handoff_reverie"
PROTOTYPE = HANDOFF / "Reverie Prototype.dc.html"
TOKENS = ROOT / "frontend" / "tokens.css"
INDEX = ROOT / "frontend" / "index.html"


def _tokens() -> dict[str, str]:
    css = TOKENS.read_text()
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"(--[\w-]+)\s*:\s*([^;]+);", css)}


def _norm(v: str) -> str:
    return re.sub(r"\s+", "", v).lower()


def _prototype_data_colours(html: str) -> set[str]:
    """Hexes that are content, not chrome: era swatches and striped photo placeholders."""
    data = set()
    for m in re.finditer(r"sw:'linear-gradient\(([^)]*)\)'", html):
        data |= set(re.findall(r"#[0-9A-Fa-f]{6}", m.group(1)))
    for m in re.finditer(r"stripes\('(#[0-9A-Fa-f]{6})','(#[0-9A-Fa-f]{6})'\)", html):
        data |= {m.group(1), m.group(2)}
    return {h.upper() for h in data}


def _index_without_era_data() -> str:
    return "\n".join(l for l in INDEX.read_text().splitlines() if 'sw:"linear-gradient' not in l)


def test_handoff_is_flat_and_marked_read_only():
    assert PROTOTYPE.exists()
    assert not (HANDOFF / "design_handoff_reverie").exists()
    assert "read-only" in (HANDOFF / "README.md").read_text().lower()


def test_index_defines_no_tokens_and_uses_no_raw_values():
    html = _index_without_era_data()
    assert not re.search(r"(?<![\w(])--[\w-]+\s*:", html), "custom properties belong in tokens.css"
    assert not re.findall(r"#[0-9A-Fa-f]{6}\b|#[0-9A-Fa-f]{3}\b(?![\w-])", html.replace("#file-input", "").replace("#add-photo", "")), "raw hex colour"
    assert "rgba(" not in html and "rgb(" not in html, "raw rgba colour"
    assert not re.findall(r"font-size:\s*\d", html), "raw font size"
    assert not re.findall(r"border-radius:\s*[1-9]", html), "raw radius"
    assert not re.findall(r"font-family:\s*'", html), "raw font stack"
    assert '<link rel="stylesheet" href="/tokens.css">' in html


def test_every_token_used_is_defined():
    tokens = _tokens()
    used = set(re.findall(r"var\((--[\w-]+)\)", INDEX.read_text()))
    assert used and not used - set(tokens), sorted(used - set(tokens))


def test_prototype_chrome_colours_are_tokens():
    html = PROTOTYPE.read_text()
    values = {_norm(v) for v in _tokens().values()}
    shadow_text = _norm(" ".join(_tokens().values()))
    hexes = {h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}\b", html)} - _prototype_data_colours(html)
    missing = sorted(h for h in hexes if _norm(h) not in values)
    assert not missing, f"prototype colours without a token: {missing}"
    rgbas = {_norm(r) for r in re.findall(r"rgba\([^)]*\)", html)}
    missing = sorted(r for r in rgbas if r not in values and r not in shadow_text)
    assert not missing, f"prototype translucent colours without a token: {missing}"


def test_prototype_type_scale_and_radii_are_tokens():
    html = PROTOTYPE.read_text()
    tokens = _tokens()
    sizes = set(re.findall(r"font-?[sS]ize:'?([\d.]+px)", html))
    type_scale = {v for k, v in tokens.items() if k.startswith("--type-")}
    assert sizes and not sizes - type_scale, sorted(sizes - type_scale)
    radii = set()
    for m in re.findall(r"border-?[rR]adius:'?([\d px]+)", html):
        radii |= {r for r in re.findall(r"\d+px", m) if r != "0px"}
    radius_scale = {v for k, v in tokens.items() if k.startswith("--radius-")}
    assert radii and not radii - radius_scale, sorted(radii - radius_scale)


def test_fonts_match_prototype():
    html = PROTOTYPE.read_text()
    for family in ("Young Serif", "Instrument Sans", "Space Mono", "Caveat"):
        assert family in html
        assert any(family in v for k, v in _tokens().items() if k.startswith("--font-"))
