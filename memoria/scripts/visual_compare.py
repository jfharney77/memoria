"""Screenshot the app's main screens next to the Reverie prototype, and date the result.

    cd memoria && python scripts/visual_compare.py            # writes design_checks/<today>/

Renders both sides in Chrome (Playwright, channel="chrome") at the prototype's 1380x900
preview size, on eight screens: album, direct, developing, takes drawer, a chosen take,
the album after keeping (toast), a tapped face with its person card, and Restore + another era.

- Prototype: design_handoff_reverie/Reverie Prototype.dc.html, driven through
  scripts/visual/dc_shim.js because the handoff does not include the Claude Design runtime.
- App: frontend/index.html + tokens.css + fonts.css (and the font files) with every /api call answered by fixtures that
  mirror the prototype's sample data, and striped placeholder images in the prototype's colours.
  No server, GPU or real photos are involved.

Output per screen: prototype PNG, app PNG, a diff PNG, and the share of pixels that differ
noticeably. The numbers are a drift signal to review by eye, not a pass/fail gate: the app
shows real images where the prototype shows labelled stripes, and it has elements the
prototype never designed (pre-flight line, take settings). results.md records the date and
the numbers; compare against the previous dated folder to spot drift.

Needs: pip install -r requirements-dev.txt, Google Chrome, and network access for Google
Fonts (the prototype loads them itself; the app side uses its own copies in frontend/fonts/).
"""
import datetime as dt
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
PROTOTYPE = REPO / "design_handoff_reverie" / "Reverie Prototype.dc.html"
SHIM = Path(__file__).resolve().parent / "visual" / "dc_shim.js"
VIEWPORT = {"width": 1380, "height": 900}
PROTO_ORIGIN = "http://prototype.reverie.test"
APP_ORIGIN = "http://app.reverie.test"
THRESHOLD = 40  # per-channel difference that counts as "noticeably different"
SCREENS = ("album", "direct", "developing", "drawer", "chosen", "kept", "face", "restore")

# The prototype's sample prints, as the app's API would return them.
PRINTS = [
    ("xmas", "the year of the train set", "DEC '98", ("#6B4F35", "#5C4430"), "Christmas morning", False, "live",
     [{"name": "Mom", "l": 16, "t": 20, "w": 17, "h": 22}, {"name": "Danny, 7", "l": 57, "t": 36, "w": 15, "h": 19}]),
    ("ball", "wrigley with dad, '74", "JUL '74", ("#4E5D45", "#43523C"), "Ballgame", False, "developing",
     [{"name": "Dad", "l": 30, "t": 18, "w": 18, "h": 23}, {"name": "You, 9", "l": 60, "t": 40, "w": 14, "h": 18}]),
    ("lake", "lake week — all seven of us", "AUG '89", ("#5C6E75", "#51636A"), "Beach vacation", False, None,
     [{"name": "Aunt June", "l": 12, "t": 24, "w": 15, "h": 19}, {"name": "Pete", "l": 68, "t": 30, "w": 14, "h": 18}]),
    ("gran", "mom's mother, 1967", "1967", ("#544A3E", "#4B4238"), "Holiday dinner", True, None,
     [{"name": "Grandma", "l": 34, "t": 16, "w": 20, "h": 26}]),
    ("bday", "five whole candles!", "MAR '02", ("#7A5F4A", "#6D5542"), "Birthday", False, "live",
     [{"name": "Lily, 5", "l": 38, "t": 30, "w": 18, "h": 24}]),
    ("school", "that backpack was bigger than him", "SEP '95", ("#4A4E63", "#414458"), "First day of school", False, None,
     [{"name": "Sam, 6", "l": 40, "t": 22, "w": 17, "h": 22}]),
]


def _stripes_svg(a: str, b: str) -> bytes:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="800" height="1000">
<defs><pattern id="s" width="28" height="28" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
<rect width="14" height="28" fill="{a}"/><rect x="14" width="14" height="28" fill="{b}"/></pattern></defs>
<rect width="100%" height="100%" fill="url(#s)"/></svg>""".encode()


def _recipe():
    return {"compiled_prompt": "", "prompt": "", "negative_prompt": "", "seed": 1, "settings": None,
            "era": None, "era_filter": None, "occasion": None, "scene": "", "directions": [],
            "source_clip_id": None, "reproducible": True}


def _clip(cid, status="done", batch="b1"):
    return {"id": cid, "status": status, "progress": None, "eta_seconds": None, "error": None,
            "settings": None, "url": f"/media/clips/{cid}.mp4", "prompt": "", "era": None,
            "occasion": None, "batch_id": batch, "kept": status == "done", "recipe": _recipe()}


def _photos():
    out = []
    for pid, caption, date, _, occ, tender, badge, _faces in PRINTS:
        out.append({"id": pid, "url": f"/media/originals/{pid}.svg", "caption": caption,
                    "tender": tender, "date": date, "occasion": occ,
                    "kept_clip": _clip(f"k-{pid}") if badge == "live" else None,
                    "developing": badge == "developing", "clip": None})
    return out


class AppFixtures:
    """Answers the app's API. The batch reports in-progress until release_batch() is called."""

    def __init__(self):
        self.batch_done = False

    def release_batch(self):
        self.batch_done = True

    def handle(self, route):
        url = urlparse(route.request.url)
        path = url.path
        if path in ("/", "/index.html"):
            return route.fulfill(path=ROOT / "frontend" / "index.html", content_type="text/html")
        if path == "/tokens.css":
            return route.fulfill(path=ROOT / "frontend" / "tokens.css", content_type="text/css")
        if path == "/fonts.css":
            return route.fulfill(path=ROOT / "frontend" / "fonts.css", content_type="text/css")
        if re.fullmatch(r"/fonts/[a-z0-9-]+\.woff2", path):
            return route.fulfill(path=ROOT / "frontend" / path.lstrip("/"), content_type="font/woff2")
        if path.startswith("/media/originals/"):
            pid = Path(path).stem
            colours = next(p[3] for p in PRINTS if p[0] == pid)
            return route.fulfill(body=_stripes_svg(*colours), content_type="image/svg+xml")
        if path.startswith("/media/clips/"):
            return route.fulfill(status=404, body="")
        if path == "/api/photos":
            return self._json(route, _photos())
        if path == "/api/albums":
            return self._json(route, [])
        m = re.match(r"^/api/photos/(\w+)/faces$", path)
        if m:
            return self._json(route, next(p[7] for p in PRINTS if p[0] == m.group(1)))
        if path == "/api/preflight":
            return self._json(route, {"ok": True, "need_gb": 6.6, "have_gb": 7.6, "takes": 1,
                                      "eta_seconds": 240, "eta_basis": "observed", "eta_load_seconds": 0,
                                      "settings": {},
                                      "message": "1 take at these settings needs about 6.6 GB of graphics "
                                                 "memory; you have 7.6 GB free of 8.0 GB. Expect about 4 minutes in all."})
        if re.match(r"^/api/photos/\w+/animate$", path):
            return self._json(route, {"batch_id": "b1", "clip_ids": ["t1", "t2", "t3"], "clip_id": "t1",
                                      "status": "queued"})
        if re.match(r"^/api/clips/\w+/keep$", path):
            return self._json(route, {"ok": True})
        if path == "/api/batches/b1":
            if self.batch_done:
                takes = [_clip(c) for c in ("t1", "t2", "t3")]
                for t in takes:
                    t["kept"] = False
            else:
                takes = [{**_clip("t1", "loading_model"), "url": None}, {**_clip("t2", "queued"), "url": None},
                         {**_clip("t3", "queued"), "url": None}]
            return self._json(route, {"batch_id": "b1", "takes": takes,
                                      "eta_seconds": None if self.batch_done else 720,
                                      "eta_basis": None if self.batch_done else "observed",
                                      "eta_load_seconds": None if self.batch_done else 0})
        return route.fulfill(status=404, body="{}", content_type="application/json")

    @staticmethod
    def _json(route, data):
        route.fulfill(body=json.dumps(data), content_type="application/json")


def _settle(page, ms=900):
    page.evaluate("document.fonts.ready")
    page.evaluate("window.scrollTo(0, 0)")  # clicks scroll their target into view
    page.mouse.move(0, 0)  # no hover states in the shots
    page.wait_for_timeout(ms)


def shoot_prototype(browser, out: Path) -> dict:
    ctx = browser.new_context(viewport=VIEWPORT, reduced_motion="reduce")
    page = ctx.new_page()
    page.route(f"{PROTO_ORIGIN}/**", lambda r: r.fulfill(
        path=SHIM if r.request.url.endswith("/support.js") else PROTOTYPE,
        content_type="application/javascript" if r.request.url.endswith("/support.js") else "text/html"))
    shots = {}
    page.goto(f"{PROTO_ORIGIN}/prototype.html")
    page.wait_for_selector("text=the shoebox from the attic")
    _settle(page)
    shots["album"] = out / "album.prototype.png"; page.screenshot(path=shots["album"])
    page.get_by_text("the year of the train set").click()
    page.wait_for_selector("text=Direct this memory")
    _settle(page)
    shots["direct"] = out / "direct.prototype.png"; page.screenshot(path=shots["direct"])
    page.evaluate("window.__dc.props.developSeconds = 600")  # hold on the first stage
    page.get_by_text("Imagine it — Sketch").click()
    _settle(page, 400)
    shots["developing"] = out / "developing.prototype.png"; page.screenshot(path=shots["developing"])
    page.evaluate("clearInterval(window.__dc._t); window.__dc.setState({developing:false, drawerOpen:true})")
    page.wait_for_selector("text=The takes")
    _settle(page, 400)
    shots["drawer"] = out / "drawer.prototype.png"; page.screenshot(path=shots["drawer"])
    page.get_by_text("TAKE 02").click()
    page.wait_for_selector("text=this one feels right")
    _settle(page, 400)
    shots["chosen"] = out / "chosen.prototype.png"; page.screenshot(path=shots["chosen"])
    page.get_by_text("Keep this imagining").click()
    page.wait_for_selector("text=Kept. The print is live")
    _settle(page, 400)
    shots["kept"] = out / "kept.prototype.png"; page.screenshot(path=shots["kept"])
    page.get_by_text("the year of the train set").click()
    page.wait_for_selector("text=Direct this memory")
    page.get_by_text("Mom", exact=True).click()
    page.wait_for_selector("text=What does Mom do next?")
    _settle(page, 400)
    shots["face"] = out / "face.prototype.png"; page.screenshot(path=shots["face"])
    page.get_by_text("Restore", exact=True).click()
    page.get_by_text("Kodachrome 60s–70s").click()
    page.wait_for_selector("text=Imagine it — Restore")
    _settle(page, 600)
    shots["restore"] = out / "restore.prototype.png"; page.screenshot(path=shots["restore"])
    ctx.close()
    return shots


def shoot_app(browser, out: Path) -> dict:
    ctx = browser.new_context(viewport=VIEWPORT, reduced_motion="reduce")
    page = ctx.new_page()
    fx = AppFixtures()
    page.route(f"{APP_ORIGIN}/**", fx.handle)
    shots = {}
    page.goto(f"{APP_ORIGIN}/")
    page.wait_for_selector("text=the year of the train set")
    _settle(page)
    shots["album"] = out / "album.app.png"; page.screenshot(path=shots["album"])
    page.locator('[data-print="xmas"]').click()
    page.wait_for_selector(".face")
    page.wait_for_selector("#preflight:not(:has-text('Checking'))")
    _settle(page)
    shots["direct"] = out / "direct.app.png"; page.screenshot(path=shots["direct"])
    page.locator("#imagine").click()
    page.wait_for_selector("#dev .dev-detail:has-text('TAKE 1 OF 3')")
    _settle(page, 400)
    shots["developing"] = out / "developing.app.png"; page.screenshot(path=shots["developing"])
    fx.release_batch()
    page.wait_for_selector(".drawer", timeout=15000)
    _settle(page, 400)
    shots["drawer"] = out / "drawer.app.png"; page.screenshot(path=shots["drawer"])
    page.locator('.take[data-take="1"]').click()
    page.wait_for_selector("text=this one feels right")
    _settle(page, 400)
    shots["chosen"] = out / "chosen.app.png"; page.screenshot(path=shots["chosen"])
    page.locator("#keep").click()
    page.wait_for_selector("#toast")
    _settle(page, 400)
    shots["kept"] = out / "kept.app.png"; page.screenshot(path=shots["kept"])
    page.locator('[data-print="xmas"]').click()
    page.wait_for_selector(".face")
    page.locator('.face[data-idx="0"]').click()
    page.wait_for_selector(".person-card")
    page.wait_for_selector("#preflight:not(:has-text('Checking'))")
    _settle(page, 400)
    shots["face"] = out / "face.app.png"; page.screenshot(path=shots["face"])
    page.locator('[data-engine="restore"]').click()
    page.locator('[data-era="Kodachrome 60s–70s"]').click()
    page.wait_for_selector("#preflight:not(:has-text('Checking'))")
    _settle(page, 600)
    shots["restore"] = out / "restore.app.png"; page.screenshot(path=shots["restore"])
    ctx.close()
    return shots


def diff(proto: Path, app: Path, out: Path) -> float:
    a = Image.open(proto).convert("RGB")
    b = Image.open(app).convert("RGB").resize(a.size)
    d = ImageChops.difference(a, b)
    # a pixel counts when any channel is over the threshold
    mask = d.point(lambda v: 255 if v > THRESHOLD else 0).convert("L").point(lambda v: 255 if v else 0)
    changed = mask.histogram()[255]
    Image.composite(Image.new("RGB", a.size, (242, 163, 60)), a.point(lambda v: v // 3), mask).save(out)
    return changed / (a.size[0] * a.size[1])


def main() -> int:
    today = dt.date.today().isoformat()
    out = ROOT / "design_checks" / today
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        proto = shoot_prototype(browser, out)
        app = shoot_app(browser, out)
        version = browser.version
        browser.close()
    rows = []
    for screen in SCREENS:
        share = diff(proto[screen], app[screen], out / f"{screen}.diff.png")
        rows.append((screen, share))
        print(f"{screen:<11} {share:6.1%} of pixels differ noticeably")
    lines = [
        f"# Reverie visual comparison — {today}",
        "",
        f"App (`frontend/index.html` + `tokens.css`, API fixtures) vs `Reverie Prototype.dc.html`, "
        f"Chrome {version}, {VIEWPORT['width']}×{VIEWPORT['height']}, reduced motion. "
        f"Generated by `scripts/visual_compare.py`; a pixel counts as different when any channel "
        f"differs by more than {THRESHOLD}/255.",
        "",
        "| Screen | Pixels that differ | Prototype | App | Diff |",
        "|---|---|---|---|---|",
    ]
    for screen, share in rows:
        lines.append(f"| {screen} | {share:.1%} | [png]({screen}.prototype.png) | [png]({screen}.app.png) "
                     f"| [png]({screen}.diff.png) |")
    results = out / "results.md"
    notes = "## Review notes\n\n_Fill in after looking at the diffs: what differs, and whether it's " \
            "intended (real photos vs placeholders, undesigned additions) or drift to fix._\n"
    if results.exists() and "## Review notes" in results.read_text():  # keep notes on a same-day rerun
        notes = results.read_text()[results.read_text().index("## Review notes"):]
    results.write_text("\n".join(lines) + "\n\n" + notes)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
