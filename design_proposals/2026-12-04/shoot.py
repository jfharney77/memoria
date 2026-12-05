"""Screenshot every proposal page, full height, at 1440 px wide.

    /home/john/fable5/memoria/memoria/.venv/bin/python shoot.py [name ...]

Writes shots/<name>.png for each <name>.html beside this script (all of them when no name
is given). A page taller than 6000 px also gets one crop per frame, shots/<name>.frame-N.png,
so the frames stay readable. Chrome is launched the same way as
memoria/scripts/visual_compare.py (Playwright, channel="chrome"), with reduced motion.
No server is needed: pages are opened from disk and link ../../memoria/frontend/tokens.css.
Needs network access for Google Fonts.
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SHOTS = HERE / "shots"
WIDTH = 1440
TALL = 6000


def main() -> int:
    names = sys.argv[1:] or sorted(p.stem for p in HERE.glob("*.html"))
    SHOTS.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": WIDTH, "height": 900}, reduced_motion="reduce")
        for name in names:
            page.goto((HERE / f"{name}.html").as_uri())
            page.wait_for_load_state("networkidle")
            page.evaluate("document.fonts.ready")
            height = page.evaluate("document.documentElement.scrollHeight")
            page.screenshot(path=str(SHOTS / f"{name}.png"), full_page=True)
            crops = 0
            for old in SHOTS.glob(f"{name}.frame-*.png"):
                old.unlink()
            if height > TALL:
                for i, block in enumerate(page.locator("section.block").all(), 1):
                    block.screenshot(path=str(SHOTS / f"{name}.frame-{i}.png"))
                    crops += 1
            print(f"{name:<18} {height:>6} px tall" + (f", {crops} frame crops" if crops else ""))
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
