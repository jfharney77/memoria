"""The page needs nothing from outside: its fonts are served here, and a
Content-Security-Policy tells the browser to load and contact nothing else.

- the policy and the other security headers, on every kind of response;
- the script hash in the policy is the hash of the inline script actually served, and it
  follows the file when the file changes;
- the page holds nothing the policy would refuse (inline handlers, javascript: links,
  anything from another host);
- /fonts.css and /fonts/<name>.woff2: content types, cache lifetime, no listing, no way out
  of the folder; the rules match what the page's tokens ask for; the licences are present.
"""
import base64
import hashlib
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
INDEX = FRONTEND / "index.html"
FONTS_CSS = FRONTEND / "fonts.css"
FONTS = FRONTEND / "fonts"

POLICY = re.compile(
    r"default-src 'none'; script-src 'sha256-[A-Za-z0-9+/]{43}='; style-src 'self' 'unsafe-inline'; "
    r"img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self'; connect-src 'self'; "
    r"base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# family -> the weights the page asks for (the old Google Fonts link asked for exactly these)
FACES = {"Young Serif": {"400"}, "Instrument Sans": {"400", "500", "600"},
         "Space Mono": {"400", "700"}, "Caveat": {"500", "600"}}


def sha256_source(script: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode() + "'"


def inline_scripts(html: str) -> list[str]:
    return re.findall(r"<script>(.*?)</script>", html, re.S)


def font_rules() -> list[dict]:
    rules = []
    for block in re.findall(r"@font-face\s*\{(.*?)\}", FONTS_CSS.read_text(encoding="utf-8"), re.S):
        rule = {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in block.split(";") if ":" in line)}
        rule["font-family"] = rule["font-family"].strip("'\"")
        rules.append(rule)
    return rules


# ------------------------------------------------------------------ headers


def test_the_page_is_served_with_the_policy_and_the_other_headers(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert POLICY.fullmatch(r.headers["content-security-policy"]), r.headers["content-security-policy"]
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.content == INDEX.read_bytes()


def test_scripts_are_allowed_by_hash_only(client):
    policy = client.get("/").headers["content-security-policy"]
    script_src = re.search(r"script-src ([^;]*);", policy).group(1)
    assert "unsafe-inline" not in script_src and "unsafe-eval" not in script_src
    assert "'self'" not in script_src and "*" not in script_src and "http" not in script_src
    # 'unsafe-inline' appears once, for styles (the page sets style="" attributes throughout)
    assert policy.count("'unsafe-inline'") == 1 and "style-src 'self' 'unsafe-inline'" in policy


def test_the_hash_in_the_policy_is_the_hash_of_the_script_that_is_served(client):
    r = client.get("/")
    scripts = inline_scripts(r.text)
    assert len(scripts) == 1 and "renderAlbum" in scripts[0]
    assert f"script-src {sha256_source(scripts[0])};" in r.headers["content-security-policy"]
    # and there is no other script in the page for the policy to have missed
    assert len(re.findall(r"<script\b", r.text)) == 1


def test_the_hash_follows_the_page_when_the_file_changes(app_module, client, tmp_path, monkeypatch):
    before = client.get("/").headers["content-security-policy"]
    page = tmp_path / "index.html"
    monkeypatch.setattr(app_module, "FRONTEND", tmp_path)

    def served(script: str, crlf=False) -> str:
        html = f"<!DOCTYPE html>\n<html><body><main></main>\n<script>{script}</script>\n</body></html>\n"
        page.write_bytes(html.replace("\n", "\r\n").encode() if crlf else html.encode())
        r = client.get("/")
        assert r.content == page.read_bytes()
        assert inline_scripts(r.text.replace("\r\n", "\n")) == [script]
        policy = r.headers["content-security-policy"]
        assert POLICY.fullmatch(policy)
        # every other response carries the policy for the page as it is now
        assert client.get("/api/photos").headers["content-security-policy"] == policy
        return re.search(r"script-src ([^;]*);", policy).group(1)

    first = served("\n'use strict';\nconsole.log('one');\n")
    assert first == sha256_source("\n'use strict';\nconsole.log('one');\n") and first not in before
    second = served("\n'use strict';\nconsole.log('two');\n")       # same length, new content
    assert second == sha256_source("\n'use strict';\nconsole.log('two');\n") != first
    # a browser reads CRLF as LF before it hashes, so the policy does too
    assert served("\n'use strict';\nconsole.log('two');\n", crlf=True) == second
    # a non-ASCII character is hashed as the UTF-8 the page is served in
    assert served("\nconst s = 'développé — ✓';\n") == sha256_source("\nconst s = 'développé — ✓';\n")

    # a page with two inline scripts lists both; one with none allows none
    page.write_text("<html><script>a()</script><p></p><script type=\"module\">b()</script></html>")
    os.utime(page, ns=(1, 1))
    policy = client.get("/").headers["content-security-policy"]
    assert f"script-src {sha256_source('a()')} {sha256_source('b()')};" in policy
    page.write_text("<html><script src=\"/app.js\"></script><p>no inline script</p></html>")
    assert "script-src 'none';" in client.get("/").headers["content-security-policy"]

    monkeypatch.undo()
    assert client.get("/").headers["content-security-policy"] == before


def test_a_missing_page_allows_no_script_at_all(app_module, client, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "FRONTEND", tmp_path)
    policy = client.get("/api/photos").headers["content-security-policy"]
    assert "script-src 'none';" in policy and POLICY.fullmatch(policy.replace("'none'; style", "'sha256-" + "A" * 43 + "='; style"))


@pytest.mark.parametrize("method, path, status", [
    ("GET", "/api/photos", 200),
    ("GET", "/tokens.css", 200),
    ("GET", "/fonts.css", 200),
    ("GET", "/fonts/caveat-v23-latin.woff2", 200),
    ("GET", "/api/clips/nope", 404),
    ("GET", "/media/originals/nope.jpg", 404),
    ("GET", "/no-such-page", 404),
    ("POST", "/api/photos", 422),
    ("POST", "/api/photos/bulk", 400),
])
def test_every_response_carries_the_headers(client, method, path, status):
    r = client.request(method, path)
    assert r.status_code == status
    assert r.headers["content-security-policy"] == client.get("/").headers["content-security-policy"]
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["x-content-type-options"] == "nosniff"


def test_refusals_by_the_apps_own_protections_carry_the_headers_too(client, upload):
    # a write from another site is still refused, and the refusal is labelled the same way
    r = client.post("/api/originals/purge", json={"photo_ids": [], "confirm_count": 0},
                    headers={"Origin": "https://elsewhere.example"})
    assert r.status_code == 403
    assert r.json()["detail"] == "This request came from another site, so Reverie ignored it."
    assert POLICY.fullmatch(r.headers["content-security-policy"])
    assert r.headers["referrer-policy"] == "no-referrer" and r.headers["x-content-type-options"] == "nosniff"
    # so is a request under a host name the app doesn't answer to
    r = client.get("/", headers={"Host": "elsewhere.example"})
    assert r.status_code == 400
    assert POLICY.fullmatch(r.headers["content-security-policy"])
    assert r.headers["referrer-policy"] == "no-referrer" and r.headers["x-content-type-options"] == "nosniff"
    # and an upload that isn't a photo
    r = client.post("/api/photos", files={"file": ("x.jpg", b"not a photo", "image/jpeg")})
    assert r.status_code == 400 and POLICY.fullmatch(r.headers["content-security-policy"])
    # media carries them as well
    photo = upload()
    r = client.get(photo["url"])
    assert r.status_code == 200 and POLICY.fullmatch(r.headers["content-security-policy"])
    assert r.headers["x-content-type-options"] == "nosniff"


def test_the_api_docs_pages_are_the_one_exception(client):
    """FastAPI's /docs loads its script from a CDN; it is a developer's page with no album
    content, so it is left without the policy rather than broken. Nothing else is exempt."""
    for path in ("/docs", "/redoc"):
        r = client.get(path)
        assert r.status_code == 200
        assert "content-security-policy" not in r.headers
        assert r.headers["referrer-policy"] == "no-referrer" and r.headers["x-content-type-options"] == "nosniff"
    for path in ("/docsx", "/documents", "/openapi.json", "/api/docs"):
        assert "content-security-policy" in client.get(path).headers, path


# ------------------------------------------------------------------ the page under the policy


def test_the_page_has_nothing_the_policy_would_refuse():
    html = INDEX.read_text(encoding="utf-8")
    markup = re.sub(r"<script>.*?</script>", "", html, flags=re.S)
    assert not re.search(r"<[^>]+\son[a-z]+\s*=", markup, re.I), "inline event handler in the markup"
    # markup the script builds: no handler attributes or javascript: links there either
    assert not re.search(r"\son(click|load|error|input|change|key\w+|mouse\w+|focus|blur|submit)\s*=\s*[\"'$\\]", html, re.I)
    assert "javascript:" not in html.lower()
    for call in ("eval(", "new Function(", "document.write(", "import("):
        assert call not in html, call
    assert not re.search(r"set(Timeout|Interval)\(\s*[\"'`]", html), "a string passed to a timer needs unsafe-eval"
    assert "<base" not in html and "<form" not in html and "<iframe" not in html and "<object" not in html


def test_the_page_and_its_stylesheets_load_nothing_from_another_host():
    for path in (INDEX, FRONTEND / "tokens.css", FONTS_CSS):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)       # comments may name a source
        assert not re.search(r"https?:|(?<![:\w])//[\w.-]+\.\w", text), f"{path.name} names another host"
        assert "@import" not in text
    html = INDEX.read_text(encoding="utf-8")
    assert "googleapis" not in html and "gstatic" not in html and "preconnect" not in html
    links = re.findall(r"<link\b[^>]*>", html)
    assert links == ['<link rel="icon" href="data:,">', '<link rel="stylesheet" href="/fonts.css">',
                     '<link rel="stylesheet" href="/tokens.css">']


# ------------------------------------------------------------------ fonts


def test_fonts_css_is_served_as_a_stylesheet(client):
    r = client.get("/fonts.css")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/css")
    assert r.content == FONTS_CSS.read_bytes()
    assert r.headers["x-content-type-options"] == "nosniff"


def test_font_rules_cover_the_families_and_weights_the_page_uses():
    rules = font_rules()
    seen: dict[str, set] = {}
    for rule in rules:
        seen.setdefault(rule["font-family"], set()).add(rule["font-weight"])
        assert rule["font-style"] == "normal"
        assert rule["font-display"] == "swap"
        assert re.fullmatch(r"url\(/fonts/[a-z0-9-]+\.woff2\) format\('woff2'\)", rule["src"]), rule["src"]
        assert re.fullmatch(r"U\+[0-9A-F]{4}(-[0-9A-F]{4})?(, U\+[0-9A-F]{4}(-[0-9A-F]{4})?)*", rule["unicode-range"])
    assert seen == FACES
    # each family and weight has at least the latin and latin-ext subsets
    for family, weights in FACES.items():
        for weight in weights:
            ranges = [r["unicode-range"] for r in rules if r["font-family"] == family and r["font-weight"] == weight]
            assert any(u.startswith("U+0000-00FF") for u in ranges), (family, weight, "latin")
            assert any(u.startswith("U+0100-02BA") for u in ranges), (family, weight, "latin-ext")
    # and they are the families the design tokens name
    tokens = (FRONTEND / "tokens.css").read_text(encoding="utf-8")
    stacks = re.findall(r"--font-[\w-]+:\s*'([^']+)'", tokens)
    assert sorted(stacks) == sorted(FACES)


def test_every_font_file_is_served_as_a_font_with_a_long_cache_life(client):
    names = sorted(set(re.findall(r"url\(/fonts/([^)]+)\)", FONTS_CSS.read_text(encoding="utf-8"))))
    on_disk = sorted(p.name for p in FONTS.glob("*.woff2"))
    assert names == on_disk and len(names) == 14        # nothing missing, nothing unused
    for name in names:
        r = client.get(f"/fonts/{name}")
        assert r.status_code == 200, name
        assert r.headers["content-type"] == "font/woff2"
        assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.content == (FONTS / name).read_bytes() and r.content[:4] == b"wOF2"
        assert re.search(r"-v\d+-", name), "the name carries the font's version, so it can be cached for good"


@pytest.mark.parametrize("path", [
    "/fonts", "/fonts/", "/fonts/.", "/fonts/../index.html", "/fonts/..%2Findex.html",
    "/fonts/%2e%2e/index.html", "/fonts/%2e%2e%2ftokens.css", "/fonts/..%5Cindex.html",
    "/fonts/....//index.html", "/fonts//caveat-v23-latin.woff2", "/fonts/sub/caveat-v23-latin.woff2",
    "/fonts/OFL-Caveat.txt", "/fonts/no-such-font.woff2", "/fonts/.woff2",
    "/fonts/caveat-v23-latin.woff2%00.txt", "/fonts/CAVEAT-V23-LATIN.WOFF2", "/fonts/caveat-v23-latin.woff",
    "/fonts/%2Fetc%2Fpasswd", "/fonts/..%2F..%2Fbackend%2Fapp.py", "/fonts/..%2F..%2Fbackend%2F.env",
])
def test_fonts_route_has_no_listing_and_no_way_out(client, path):
    r = client.get(path, follow_redirects=False)
    assert r.status_code == 404, (path, r.status_code)
    assert r.headers["content-type"] == "application/json"
    assert b"woff2" not in r.content and b"OFL" not in r.content and b"<" not in r.content


def test_a_link_out_of_the_fonts_folder_is_not_followed_to_other_files(app_module, client, tmp_path, monkeypatch):
    """Only names of the font pattern are looked up, so a file elsewhere can't be reached
    even when the folder is somewhere unexpected."""
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    (tmp_path / "secret.woff2").write_bytes(b"wOF2 not for serving")
    (fonts / "real-v1-latin.woff2").write_bytes(b"wOF2 a font")
    (fonts / "nested").mkdir()
    (fonts / "nested" / "deep-v1-latin.woff2").write_bytes(b"wOF2 nested")
    monkeypatch.setattr(app_module, "FONTS_DIR", fonts)
    assert client.get("/fonts/real-v1-latin.woff2").content == b"wOF2 a font"
    for path in ("/fonts/..%2Fsecret.woff2", "/fonts/../secret.woff2", "/fonts/nested%2Fdeep-v1-latin.woff2",
                 "/fonts/nested/deep-v1-latin.woff2", "/fonts/nested"):
        assert client.get(path).status_code == 404, path


def test_each_family_has_its_licence_beside_the_files():
    licences = {"Caveat": "Copyright 2014 The Caveat Project Authors (https://github.com/googlefonts/caveat)",
                "InstrumentSans": "Copyright 2022 The Instrument Sans Project Authors (https://github.com/Instrument/instrument-sans)",
                "SpaceMono": "Copyright 2016 The Space Mono Project Authors (https://github.com/googlefonts/spacemono)",
                "YoungSerif": "Copyright 2023 The Young Serif Project Authors (https://github.com/noirblancrouge/YoungSerif)"}
    assert sorted(p.name for p in FONTS.glob("OFL-*.txt")) == sorted(f"OFL-{k}.txt" for k in licences)
    for family, copyright_line in licences.items():
        text = (FONTS / f"OFL-{family}.txt").read_text(encoding="utf-8")
        assert text.splitlines()[0] == copyright_line
        assert "This Font Software is licensed under the SIL Open Font License, Version 1.1." in text
        assert "SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007" in text
        assert "PERMISSION & CONDITIONS" in text and "TERMINATION" in text    # the whole licence, not a pointer
    # nothing else lives in the folder
    assert {p.suffix for p in FONTS.iterdir()} == {".woff2", ".txt"}
