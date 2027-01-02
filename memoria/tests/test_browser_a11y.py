"""Keyboard and accessibility tests: the real page, driven without a mouse.

Same setup as tests/test_browser.py (its server, its fixtures, its page driver): each test
gets a fresh browser_server.py subprocess and a headless Chrome context, and fails on any
unexpected console error, page error, stray request or server traceback. The module skips
when Playwright, Chrome or an ffmpeg binary is missing.

What is checked here and nowhere else:
- the main flow end to end with Tab, Shift+Tab, Enter, Space and Escape only;
- quiet modals: dialog role and label, where focus lands, the Tab trap, Escape, and focus
  going back to what opened them;
- focus staying on the same logical control when a choice re-renders the screen, and the
  caret staying put in a text field;
- the developing overlay and the takes drawer: focus in, Escape out, focus back, and the
  overlay being updated in place rather than rebuilt on every poll;
- every control having an accessible name (read from Chrome's accessibility tree), no
  positive tabindex, and no click target that is not a button;
- the live regions for toasts and the pre-flight line.
"""
import sqlite3

import pytest

from test_browser import (  # noqa: F401  (the fixtures are used by name)
    TIMEOUT_MS, Reverie, chrome, expect, file_payload, jpeg, launch, rv, sample_mp4, servers,
)

pytestmark = pytest.mark.browser

FOCUS_KEY = "document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.k || null : null"
# Roles a person operates or is interrupted by: each must have a name.
NAMED_ROLES = {"button", "textbox", "link", "checkbox", "radio", "combobox", "listbox", "slider",
               "switch", "tab", "menuitem", "searchbox", "dialog", "alertdialog", "progressbar",
               "region", "group", "video", "image"}


# ------------------------------------------------------------------ helpers


def focus_key(page):
    """The stable key (data-k) of the focused control, or None."""
    return page.evaluate(FOCUS_KEY)


def expect_focus(page, key: str):
    page.wait_for_function(f"k => ({FOCUS_KEY}) === k", arg=key)


def tab_to(page, selector: str, back=False, limit=60):
    """Press Tab (or Shift+Tab) until the focused element matches. Fails if it never does,
    so a control that cannot be reached from the keyboard cannot pass."""
    seen = []
    for _ in range(limit):
        page.keyboard.press("Shift+Tab" if back else "Tab")
        if page.evaluate("s => !!document.activeElement && document.activeElement.matches(s)", selector):
            return
        seen.append(page.evaluate("document.activeElement ? (document.activeElement.dataset.k"
                                  " || document.activeElement.id || document.activeElement.tagName) : null"))
    raise AssertionError(f"Tab never reached {selector}; it visited {seen}")


def ax_nodes(page) -> list[dict]:
    """Chrome's accessibility tree, flattened to role/name pairs for nodes it exposes."""
    cdp = page.context.new_cdp_session(page)
    try:
        nodes = cdp.send("Accessibility.getFullAXTree")["nodes"]
    finally:
        cdp.detach()
    return [{"role": n.get("role", {}).get("value", ""), "name": (n.get("name", {}).get("value") or "").strip()}
            for n in nodes if not n.get("ignored")]


def audit(page, expect_buttons: list[str]) -> list[dict]:
    """Every control on the screen as it stands: named, in the natural tab order, a real control."""
    nodes = ax_nodes(page)
    unnamed = [n for n in nodes if n["role"] in NAMED_ROLES and not n["name"]]
    assert not unnamed, f"controls with no accessible name: {unnamed}"
    names = [n["name"] for n in nodes if n["role"] == "button"]
    for wanted in expect_buttons:
        assert wanted in names, f"no button named {wanted!r} among {names}"
    tabindexes = page.evaluate("[...document.querySelectorAll('[tabindex]')].map(e => e.getAttribute('tabindex'))")
    assert set(tabindexes) <= {"0", "-1"}, f"positive or odd tabindex: {tabindexes}"
    # nothing clickable that is not a control: a pointer cursor only on buttons (the take
    # card is the one wrapper, and it holds a button that fills it)
    strays = page.evaluate("""() => [...document.querySelectorAll('body *')].filter(el => {
        if (getComputedStyle(el).cursor !== 'pointer') return false;
        if (el.parentElement && getComputedStyle(el.parentElement).cursor === 'pointer') return false;
        return !el.closest('button, [role="button"], label, .take');
    }).map(el => el.outerHTML.slice(0, 120))""")
    assert not strays, f"click targets that are not controls: {strays}"
    # and every control that takes focus says what it is
    bare = page.evaluate("""() => [...document.querySelectorAll('[role="button"]')]
        .filter(el => el.getAttribute('tabindex') !== '0').map(el => el.outerHTML.slice(0, 120))""")
    assert not bare, f"role=button without tabindex=0: {bare}"
    return nodes


def set_tender(server, photo_id: str):
    conn = sqlite3.connect(server.data / "memoria.db", timeout=5)
    with conn:
        conn.execute("UPDATE photos SET tender=1 WHERE id=?", (photo_id,))
    conn.close()


# ------------------------------------------------------------------ the main flow, keyboard only


def test_main_flow_with_the_keyboard_only(rv):
    page, server = rv.page, rv.server
    assert page.evaluate("document.documentElement.lang") == "en"
    assert page.title() == "Reverie — the shoebox from the attic"
    expect(page.get_by_role("heading", level=1)).to_have_text("Reverie.")

    # add a photo: the tab is a button, and Enter on it opens the file chooser
    tab_to(page, "#add-photo")
    with page.expect_file_chooser() as chooser:
        page.keyboard.press("Enter")
    with page.expect_response(lambda r: r.request.method == "POST" and "/api/photos?" in r.url) as info:
        chooser.value.set_files({"name": "train-set.jpg", "mimeType": "image/jpeg", "buffer": jpeg()})
        rv.modal.wait_for()
        expect(rv.modal).to_have_attribute("role", "dialog")
        expect(rv.modal.locator("#modal-input")).to_be_focused()
        page.keyboard.type("the year of the train set")
        page.keyboard.press("Enter")
    pid = info.value.json()["id"]
    rv.print_(pid).wait_for()
    expect(rv.modal).to_have_count(0)
    expect_focus(page, "add-photo")               # back on what opened the dialog, after the re-render

    # the album's order is the next stop, a toggle that says whether it is on
    page.keyboard.press("Tab")
    expect_focus(page, "by-taken")
    expect(page.locator("#by-taken")).to_have_attribute("aria-pressed", "false")
    # then the backup, the last control in the row
    page.keyboard.press("Tab")
    expect_focus(page, "backup")
    # the print is one control, named from its caption and date
    page.keyboard.press("Tab")
    expect_focus(page, f"print:{pid}")
    date = rv.print_(pid).locator(".tape").inner_text() if rv.print_(pid).locator(".tape").count() else None
    label = rv.print_(pid).get_attribute("aria-label")
    assert label.startswith("the year of the train set, ") and (date is None or date in label)
    assert not label.endswith(("live", "developing", "tender"))
    with page.expect_response(lambda r: r.url.endswith(f"/api/photos/{pid}/faces")):
        page.keyboard.press("Enter")
    expect(page.get_by_role("heading", level=1)).to_have_text("Direct this memory")
    assert page.title() == "Reverie — Direct this memory: the year of the train set"
    expect_focus(page, "top")                     # the new screen starts at its header
    page.locator("#preflight:not(:has-text('Checking'))").wait_for()

    # the first stop is the way back; then the controls in reading order
    page.keyboard.press("Tab")
    expect_focus(page, "back")
    tab_to(page, "#scene")
    page.keyboard.type("she blows out the candles holdtake")
    tab_to(page, '[data-occ="Birthday"]')
    page.keyboard.press("Space")
    expect(page.locator('[data-occ="Birthday"]')).to_have_attribute("aria-pressed", "true")
    expect_focus(page, "occ:Birthday")
    tab_to(page, '[data-era="Faded 80s print"]')
    page.keyboard.press("Enter")
    expect(page.locator('[data-era="Faded 80s print"]')).to_have_attribute("aria-pressed", "true")
    expect(page.locator('[data-era="90s camcorder"]')).to_have_attribute("aria-pressed", "false")
    expect_focus(page, "era:Faded 80s print")
    tab_to(page, '[data-takes="2"]')
    page.keyboard.press("Space")
    expect(page.locator('[data-takes="2"]')).to_have_attribute("aria-pressed", "true")
    expect_focus(page, "takes:2")
    expect(page.locator("#scene")).to_have_value("she blows out the candles holdtake")   # typing survived it all
    page.locator("#preflight:not(:has-text('Checking'))").wait_for()

    # start imagining: the overlay takes focus and holds it
    tab_to(page, "#imagine")
    with page.expect_response(lambda r: r.url.endswith("/animate")) as animate:
        page.keyboard.press("Enter")
    batch = animate.value.json()
    assert animate.value.request.post_data_json["occasion"] == "Birthday"
    assert animate.value.request.post_data_json["era"] == "Faded 80s print"
    rv.wait_developing()
    expect(rv.dev).to_have_attribute("role", "dialog")
    expect(rv.dev).to_have_attribute("aria-modal", "true")
    expect(page.locator("#dev-close")).to_be_focused()
    page.keyboard.press("Tab")
    expect(page.locator("#dev-stop")).to_be_focused()
    page.keyboard.press("Tab")
    expect(page.locator("#dev-close")).to_be_focused()   # nothing behind it can be reached
    page.keyboard.press("Shift+Tab")
    expect(page.locator("#dev-stop")).to_be_focused()

    # Escape is CLOSE — IT KEEPS DEVELOPING: back to the album, on the print
    page.keyboard.press("Escape")
    expect(rv.dev).to_have_count(0)
    expect(page.locator(".tagline")).to_be_visible()
    expect_focus(page, f"print:{pid}")
    expect(rv.print_(pid)).to_have_attribute("aria-label", "the year of the train set, " + label.split(", ", 1)[1] + ", developing")
    server.release()

    # reopen the print: the takes arrive in the drawer, and focus goes to it
    page.keyboard.press("Enter")
    rv.wait_takes(2)
    assert rv.take_ids() == batch["clip_ids"]
    expect(rv.drawer).to_be_focused()
    expect(rv.drawer).to_have_attribute("role", "region")
    expect(page.get_by_role("region", name="The takes")).to_have_count(1)

    # move to a take; DETAILS is its own stop and does not choose the take
    tab_to(page, '.take[data-take="0"] .take-choose')
    choose = page.locator('.take[data-take="0"] .take-choose')
    expect(choose).to_have_attribute("aria-label", "Take 1")
    expect(choose).to_have_attribute("aria-pressed", "false")
    page.keyboard.press("Tab")
    expect_focus(page, f"take-details:{batch['clip_ids'][0]}")
    page.keyboard.press("Enter")
    rv.modal.wait_for()
    expect(rv.modal).to_contain_text("How take 01 was made")
    expect(page.get_by_role("dialog", name="How take 01 was made")).to_have_count(1)
    expect(rv.modal_button("Close")).to_be_focused()
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    rv.wait_takes(2)
    expect_focus(page, f"take-details:{batch['clip_ids'][0]}")   # back where DETAILS was opened
    expect(page.locator(".take.on")).to_have_count(0)
    assert len(server.calls()) == 2                              # looking made nothing

    # choose take 2 with Space, change to take 1 with Enter, and back
    tab_to(page, '.take[data-take="1"] .take-choose')
    page.keyboard.press("Space")
    expect(page.locator(".take.on .take-label")).to_have_text("TAKE 02")
    expect(page.locator('.take[data-take="1"] .take-choose')).to_have_attribute("aria-pressed", "true")
    expect_focus(page, f"take:{batch['clip_ids'][1]}")
    tab_to(page, '.take[data-take="0"] .take-choose', back=True)
    page.keyboard.press("Enter")
    expect(page.locator(".take.on .take-label")).to_have_text("TAKE 01")
    expect(page.locator('.take[data-take="1"] .take-choose')).to_have_attribute("aria-pressed", "false")
    tab_to(page, '.take[data-take="1"] .take-choose')
    page.keyboard.press("Enter")
    expect(page.locator(".take.on .take-label")).to_have_text("TAKE 02")

    # keep it: the album again, focus on the print, which now says it is live
    tab_to(page, "#keep")
    expect(page.locator("#keep")).to_have_text("Keep this imagining")
    page.keyboard.press("Enter")
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Kept. The print is live — the original stays untouched.")
    expect(page.locator(".tagline")).to_be_visible()
    expect_focus(page, f"print:{pid}")
    expect(rv.print_(pid)).to_have_attribute("aria-label", "the year of the train set, " + label.split(", ", 1)[1] + ", live")
    assert page.title() == "Reverie — the shoebox from the attic"
    kept = server.rows("SELECT id FROM clips WHERE kept=1")
    assert [r["id"] for r in kept] == [batch["clip_ids"][1]]
    assert server.calls()[0]["prompt"].startswith("She blows out the candles holdtake. ")


# ------------------------------------------------------------------ modals


def test_modal_traps_focus_closes_on_escape_and_returns_focus(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("lake week")
    rv.open(pid)

    page.locator("#remove-photo").focus()
    page.keyboard.press("Enter")
    rv.modal.wait_for()
    dialog = page.get_by_role("dialog", name="Remove this print?")
    expect(dialog).to_have_count(1)
    expect(dialog).to_have_attribute("aria-modal", "true")
    assert "Every imagining of it is discarded now." in page.evaluate(
        "document.getElementById(document.querySelector('.modal').getAttribute('aria-describedby')).textContent")
    expect(rv.modal_button("Keep it")).to_be_focused()           # the one that changes nothing
    assert page.evaluate("document.getElementById('app').inert") is True

    # Tab and Shift+Tab go round inside the dialog and nowhere else
    for key, name in (("Tab", "Remove"), ("Tab", "Keep it"), ("Tab", "Remove"),
                      ("Shift+Tab", "Keep it"), ("Shift+Tab", "Remove"), ("Shift+Tab", "Keep it")):
        page.keyboard.press(key)
        expect(rv.modal_button(name)).to_be_focused()
        assert page.evaluate("!!document.activeElement.closest('.modal')")

    # Escape is the same as clicking outside: nothing happens, and focus goes back
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    expect(page.locator("#remove-photo")).to_be_focused()
    assert page.evaluate("document.getElementById('app').inert") is False
    assert server.rows("SELECT removed_at FROM photos WHERE id=?", (pid,))[0]["removed_at"] is None
    expect(page.locator(".direct-header")).to_contain_text("Direct this memory")

    # Space opens it too; the button that acts is one Shift+Tab away
    page.keyboard.press("Space")
    rv.modal.wait_for()
    expect(rv.modal_button("Keep it")).to_be_focused()
    page.keyboard.press("Enter")                                  # "Keep it"
    expect(rv.modal).to_have_count(0)
    expect(page.locator("#remove-photo")).to_be_focused()
    assert server.rows("SELECT removed_at FROM photos WHERE id=?", (pid,))[0]["removed_at"] is None

    # a dialog with a text field: focus starts in it, it is named by the title, Escape cancels
    rv.back_to_album()
    page.locator("#add-photo").focus()
    rv.choose_file(data=jpeg((200, 10, 10)))
    rv.modal.wait_for()
    field = rv.modal.locator("#modal-input")
    expect(field).to_be_focused()
    expect(page.get_by_role("textbox", name="A caption for this one?")).to_have_count(1)
    page.keyboard.type("never added")
    page.keyboard.press("Tab")
    expect(rv.modal_button("Add to the shoebox")).to_be_focused()
    page.keyboard.press("Tab")
    expect(rv.modal_button("Skip")).to_be_focused()
    page.keyboard.press("Tab")
    expect(field).to_be_focused()
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    expect(page.locator("#add-photo")).to_be_focused()
    expect(rv.prints).to_have_count(1)
    assert server.rows("SELECT COUNT(*) AS n FROM photos")[0]["n"] == 1


def test_tender_print_is_confirmed_from_the_keyboard(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("mom's mother, 1967")
    set_tender(server, pid)
    rv.goto()
    rv.print_(pid).wait_for()
    expect(rv.print_(pid).locator(".badge")).to_have_text("◦ TENDER")

    tab_to(page, f'[data-print="{pid}"]')
    assert rv.print_(pid).get_attribute("aria-label").endswith(", tender")
    page.keyboard.press("Space")
    rv.modal.wait_for()
    expect(page.get_by_role("dialog", name="This one is marked tender.")).to_have_count(1)
    expect(rv.modal_button("Not now")).to_be_focused()
    page.keyboard.press("Enter")                                  # Not now
    expect(rv.modal).to_have_count(0)
    expect(page.locator(".tagline")).to_be_visible()              # still the album
    expect(rv.print_(pid)).to_be_focused()

    page.keyboard.press("Enter")
    rv.modal.wait_for()
    page.keyboard.press("Escape")                                 # Escape is also "not now"
    expect(rv.modal).to_have_count(0)
    expect(page.locator(".tagline")).to_be_visible()
    expect(rv.print_(pid)).to_be_focused()

    page.keyboard.press("Enter")
    rv.modal.wait_for()
    page.keyboard.press("Shift+Tab")
    expect(rv.modal_button("Open")).to_be_focused()
    page.keyboard.press("Enter")
    expect(rv.modal).to_have_count(0)
    expect(page.get_by_role("heading", level=1)).to_have_text("Direct this memory")
    assert page.title() == "Reverie — Direct this memory: mom's mother, 1967"
    expect_focus(page, "top")


# ------------------------------------------------------------------ focus across re-renders


def test_focus_stays_on_a_control_after_it_re_renders_the_screen(rv):
    page, server = rv.page, rv.server
    first = rv.upload("christmas morning")
    second = rv.upload("five whole candles", color=(20, 120, 60))
    server.seed_faces(first, [
        {"name": "Mom", "l": 10, "t": 15, "w": 16, "h": 22},
        {"name": "Danny, 7", "l": 42, "t": 20, "w": 16, "h": 22},
    ])

    def press_and_stay(selector: str, key: str, pressed=True):
        target = page.locator(selector)
        target.focus()
        page.evaluate("s => { document.querySelector(s).dataset.stale = '1'; }", selector)
        page.keyboard.press(key)
        # the screen was rebuilt (the marked node is gone) and focus is on the new one
        page.wait_for_function("s => { const el = document.querySelector(s);"
                               " return el && !el.dataset.stale && el === document.activeElement; }", arg=selector)
        if pressed is not None:
            expect(target).to_have_attribute("aria-pressed", "true" if pressed else "false")

    rv.open(first)
    press_and_stay('[data-occ="Christmas morning"]', "Enter")
    expect(page.locator('[data-occ="Christmas morning"]')).to_have_attribute("aria-describedby", "occasion-note")
    press_and_stay('[data-occ="Ballgame"]', "Space")
    expect(page.locator('[data-occ="Christmas morning"]')).to_have_attribute("aria-pressed", "false")
    press_and_stay('[data-era="Kodachrome 60s–70s"]', "Space")
    press_and_stay('[data-era="Disposable 2000s"]', "Enter")
    press_and_stay('[data-takes="3"]', "Enter")
    press_and_stay('[data-seconds="3"]', "Space")
    press_and_stay('[data-size="small"]', "Enter")
    expect(page.locator(".chip.on")).to_have_text(["Ballgame", "3 takes", "3 seconds", "Small size"])
    press_and_stay('[data-engine="restore"]', "Space")
    expect(page.locator("#imagine")).to_have_text("Imagine it — Restore")
    press_and_stay('[data-engine="sketch"]', "Enter")
    expect(page.locator('[data-engine="restore"]')).to_have_attribute("aria-pressed", "false")

    # the focus ring shows for the keyboard and never for the mouse
    ring = "(() => { const c = getComputedStyle(document.activeElement); return [c.outlineStyle, c.outlineWidth]; })()"
    for selector in ('[data-occ="Birthday"]', '[data-era="Faded 80s print"]', '[data-engine="sketch"]', "#imagine",
                     "#back", "#suggest", "#remove-photo", '.face[data-idx="0"]'):
        page.locator(selector).focus()
        page.keyboard.press("Shift+Tab")
        page.keyboard.press("Tab")
        expect(page.locator(selector)).to_be_focused()
        assert page.evaluate(ring) == ["solid", "2px"], selector
    for selector in ('[data-occ="Birthday"]', '[data-era="Faded 80s print"]', '[data-takes="1"]'):
        page.locator(selector).click()
        expect(page.locator(selector)).to_be_focused()            # kept through the re-render all the same
        assert page.evaluate(ring)[0] == "none", selector

    # faces: named buttons with a pressed state; CLEAR hands focus back to the face
    face = page.locator('.face[data-idx="0"]')
    expect(face).to_have_attribute("aria-label", "Direct Mom")
    expect(page.get_by_role("button", name="Direct Danny, 7")).to_have_count(1)
    press_and_stay('.face[data-idx="0"]', "Enter")
    expect(page.locator(".person-card")).to_have_count(1)
    expect(page.get_by_role("group", name="Mom")).to_have_count(1)
    expect(page.get_by_role("textbox", name="What does Mom do next?")).to_have_count(1)
    press_and_stay('.face[data-idx="0"]', "Space", pressed=False)
    expect(page.locator(".person-card")).to_have_count(0)
    press_and_stay('.face[data-idx="1"]', "Space")
    clear = page.get_by_role("button", name="Clear Danny, 7")
    clear.focus()
    page.keyboard.press("Enter")
    expect(page.locator(".person-card")).to_have_count(0)
    expect(page.locator('.face[data-idx="1"]')).to_be_focused()

    # typing is never interrupted: a re-render keeps the field, its text and the caret
    press_and_stay('.face[data-idx="0"]', "Enter")
    for selector in ("#scene", '[data-dir-field="action"]', '[data-dir-field="line"]'):
        box = page.locator(selector)
        box.focus()
        page.keyboard.type("abcd")
        page.keyboard.press("ArrowLeft")
        page.keyboard.press("ArrowLeft")
        page.evaluate("s => { document.querySelector(s).dataset.stale = '1'; renderDirect(); }", selector)
        page.wait_for_function("s => !document.querySelector(s).dataset.stale", arg=selector)
        expect(box).to_be_focused()
        page.keyboard.type("XY")
        expect(box).to_have_value("abXYcd")

    # the album: the tab filter keeps focus, and coming back lands on the print that was open
    rv.back_to_album()
    expect(rv.print_(first)).to_be_focused()
    press_and_stay('.tab[data-tab="EVERYTHING"]', "Enter")
    rv.print_(second).focus()
    page.evaluate("renderAlbum()")
    expect(rv.print_(second)).to_be_focused()
    with page.expect_response(lambda r: r.url.endswith(f"/api/photos/{second}/faces")):
        page.keyboard.press("Enter")
    expect_focus(page, "top")
    page.keyboard.press("Tab")
    expect_focus(page, "back")
    page.keyboard.press("Enter")
    expect(page.locator(".tagline")).to_be_visible()
    expect(rv.print_(second)).to_be_focused()


# ------------------------------------------------------------------ overlay and drawer


def test_overlay_is_updated_in_place_and_drawer_closes_on_escape(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("lake week")
    rv.open(pid)
    page.locator("#scene").fill("the dock creaks holdtake")
    page.locator("#imagine").focus()
    page.keyboard.press("Enter")
    rv.wait_developing()

    # the overlay is one element for the whole batch; a poll with no news writes nothing
    expect(page.get_by_role("dialog", name="Developing")).to_have_count(1)
    for part in ("#dev-stage-text", "#dev-detail-text"):
        expect(page.locator(part)).to_have_attribute("aria-live", "polite")
    expect(page.locator("#dev .dev-bar")).to_have_attribute("role", "progressbar")
    page.evaluate("""() => {
        document.getElementById('dev').dataset.sameNode = '1';
        window.__writes = 0;
        new MutationObserver(m => { window.__writes += m.length; }).observe(
            document.getElementById('dev'), {subtree: true, childList: true, characterData: true});
    }""")
    before = page.locator("#dev .dev-detail").inner_text()
    answered = "performance.getEntriesByType('resource').filter(e => e.name.includes('/api/batches/')).length"
    page.wait_for_function(f"n => {answered} >= n", arg=page.evaluate(answered) + 4)   # four more polls came back
    assert page.locator("#dev .dev-detail").inner_text() == before
    assert page.evaluate("document.getElementById('dev').dataset.sameNode") == "1"
    assert page.evaluate("window.__writes") == 0
    expect(page.locator("#dev-close")).to_be_focused()            # and focus was never dropped

    # STOP from the keyboard: the overlay goes, and focus returns to the button that began it
    page.keyboard.press("Tab")
    expect(page.locator("#dev-stop")).to_be_focused()
    page.keyboard.press("Enter")
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Stopped. Nothing was made, and the photo is unchanged.")
    expect(rv.dev).to_have_count(0)
    expect(page.locator("#imagine")).to_be_focused()
    assert page.evaluate("document.getElementById('app').inert") is False

    # takes that develop while the page is open: the drawer takes focus; Escape is CLOSE
    page.locator("#scene").fill("the dock creaks")
    page.locator("#imagine").focus()
    with page.expect_response(lambda r: r.url.endswith("/animate")) as animate:
        page.keyboard.press("Space")
    clip = animate.value.json()["clip_ids"][0]
    rv.wait_takes(1)
    expect(rv.dev).to_have_count(0)
    expect(rv.drawer).to_be_focused()
    page.keyboard.press("Tab")
    expect_focus(page, "close-drawer")
    expect(page.get_by_role("button", name="Close the takes")).to_have_count(1)
    page.keyboard.press("Tab")
    expect_focus(page, f"take:{clip}")
    page.keyboard.press("Tab")
    expect_focus(page, f"take-details:{clip}")
    page.keyboard.press("Tab")
    expect_focus(page, f"take-discard:{clip}")
    page.keyboard.press("Tab")
    expect_focus(page, "keep")
    page.keyboard.press("Enter")                                  # no take chosen: nothing is kept
    expect(page.locator("#keep")).to_have_text("Choose a take first")
    expect(rv.drawer).to_be_visible()
    page.keyboard.press("Tab")
    expect_focus(page, "reroll")
    page.keyboard.press("Escape")
    expect(rv.drawer).to_have_count(0)
    expect(page.locator("#imagine")).to_be_focused()
    assert server.rows("SELECT COUNT(*) AS n FROM clips WHERE kept=1")[0]["n"] == 0


# ------------------------------------------------------------------ names, roles, live regions


def test_every_control_has_a_name_on_every_screen(rv):
    page, server = rv.page, rv.server
    assert not [t for t in page.evaluate("[...document.querySelectorAll('[tabindex]')].map(e => e.tabIndex)") if t > 0]
    audit(page, ["EVERYTHING", "+ ADD A PHOTO"])                 # the empty album

    pid = rv.upload("the year of the train set")
    server.seed_faces(pid, [{"name": "Mom", "l": 10, "t": 15, "w": 16, "h": 22},
                            {"name": "Danny, 7", "l": 42, "t": 20, "w": 16, "h": 22}])
    rv.open(pid)
    page.locator('.face[data-idx="0"]').click()
    page.locator('[data-occ="Christmas morning"]').click()
    nodes = audit(page, ["Back to the shoebox", "Direct Mom", "Direct Danny, 7", "Clear Mom", "SUGGEST ONE",
                         "Christmas morning", "1 take", "5 seconds", "Standard size",
                         "REMOVE FROM THE SHOEBOX", "Imagine it — Sketch"])
    buttons = [n["name"] for n in nodes if n["role"] == "button"]
    assert any(b.startswith("90s camcorder") for b in buttons) and any(b.startswith("Sketch ") for b in buttons)
    textboxes = sorted(n["name"] for n in nodes if n["role"] == "textbox")
    assert textboxes == ["What do they say? (optional — spoken in their voice)", "What does Mom do next?",
                         "What happens in the scene?"]
    groups = {n["name"] for n in nodes if n["role"] == "group"}
    assert {"OCCASION PACK", "ERA", "HOW TO IMAGINE IT", "Takes", "Length", "Size", "Mom"} <= groups
    headings = [n["name"] for n in nodes if n["role"] == "heading"]
    assert {"Direct this memory", "OCCASION PACK", "ERA", "HOW TO IMAGINE IT", "HOW MUCH TO MAKE"} <= set(headings)
    assert page.evaluate("[...document.querySelectorAll('h1')].map(h => h.textContent)") == ["Direct this memory"]
    # single-choice groups say which one is chosen without colour
    assert page.evaluate("""() => ['occ', 'era', 'engine', 'takes', 'seconds', 'size'].map(a =>
        [...document.querySelectorAll(`[data-${a}]`)].filter(e => e.getAttribute('aria-pressed') === 'true').length)""") \
        == [1, 1, 1, 1, 1, 1]
    assert page.evaluate("[...document.querySelectorAll('[aria-pressed=\"true\"]')].every(e => e.classList.contains('on'))")

    # the developing overlay
    page.locator("#scene").fill("snow starts falling holdtake")
    page.locator('[data-takes="2"]').click()
    rv.imagine()
    rv.wait_developing()
    nodes = audit(page, ["CLOSE — IT KEEPS DEVELOPING", "STOP MAKING THIS"])
    assert [n["name"] for n in nodes if n["role"] == "dialog"] == ["Developing"]
    server.release()

    # the takes drawer
    rv.wait_takes(2)
    nodes = audit(page, ["Close the takes", "Take 1", "Take 2", "Details of take 1", "Discard take 1",
                         "Details of take 2", "Discard take 2", "Choose a take first", "Imagine again"])
    assert "The takes" in [n["name"] for n in nodes if n["role"] == "region"]
    assert page.locator(".drawer video").evaluate_all("vs => vs.map(v => v.getAttribute('aria-label'))") \
        == ["Take 1 preview", "Take 2 preview"]

    # a quiet modal over the drawer, and the recipe dialog
    rv.takes.nth(1).locator("[data-discard]").click()
    rv.modal.wait_for()
    nodes = audit(page, ["Discard", "Keep it around"])
    assert [n["name"] for n in nodes if n["role"] == "dialog"] == ["Discard take 02?"]
    rv.modal_button("Keep it around").click()
    rv.takes.nth(0).locator("[data-recipe]").click()
    rv.modal.wait_for()
    audit(page, ["Regenerate with this exact prompt", "Tweak prompt", "Close"])
    rv.modal_button("Tweak prompt").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("Tweak the prompt")
    nodes = audit(page, ["Imagine with this prompt", "Cancel"])
    assert "Tweak the prompt" in [n["name"] for n in nodes if n["role"] == "textbox"]
    rv.modal_button("Cancel").click()

    # keep one: the album with a live print, then Direct with the kept-clip links
    rv.wait_takes(2)
    rv.takes.nth(0).click()
    expect(page.locator('.take[data-take="0"] .take-choose')).to_have_attribute("aria-pressed", "true")
    page.locator("#keep").click()
    rv.toast.wait_for()
    nodes = audit(page, ["EVERYTHING", "CHRISTMAS MORNING", "+ ADD A PHOTO"])
    prints = [n["name"] for n in nodes if n["role"] == "button" and n["name"].startswith("the year of the train set")]
    assert len(prints) == 1 and prints[0].endswith(", live")
    assert rv.print_(pid).locator("video").get_attribute("aria-label") == "Live imagining of the year of the train set"
    expect(page.locator('.tab[data-tab="EVERYTHING"]')).to_have_attribute("aria-pressed", "true")
    expect(page.locator('.tab[data-tab="occ:CHRISTMAS MORNING"]')).to_have_attribute("aria-pressed", "false")
    rv.open(pid)
    audit(page, ["HOW THIS WAS MADE", "DISCARD THE LIVE IMAGINING", "REMOVE FROM THE SHOEBOX"])


def test_toasts_preflight_and_failures_are_announced(launch):
    rv = launch(gpu="none")
    page, server = rv.page, rv.server
    # the toast region is there before any toast, so a screen reader hears the first one
    region = page.locator("#toasts")
    expect(region).to_have_attribute("role", "status")
    expect(region).to_have_attribute("aria-live", "polite")
    expect(rv.toast).to_have_count(0)

    pid = rv.upload("christmas morning")
    server.seed_faces(pid, [{"name": f"Person {i}", "l": 10 + 30 * i, "t": 15, "w": 16, "h": 22} for i in range(3)])
    rv.open(pid)
    for i in range(3):
        page.locator(f'.face[data-idx="{i}"]').focus()
        page.keyboard.press("Enter")
    expect(page.locator("#toasts > #toast")).to_have_text("Sketch can direct two people at most — try Restore for more.")
    expect(page.locator('.face[data-idx="2"]')).to_have_attribute("aria-pressed", "false")
    expect(page.locator('.face[data-idx="2"]')).to_be_focused()

    # the pre-flight line is a polite live region that is updated, not replaced
    line = rv.preflight
    expect(line).to_have_attribute("aria-live", "polite")
    expect(line).to_have_attribute("role", "status")
    expect(line).to_have_class("preflight warn")
    warning = line.inner_text()
    assert warning.startswith("Sketch needs an NVIDIA graphics card and none was found.")
    page.evaluate("document.getElementById('preflight').dataset.sameNode = '1'")
    server.set_gpu("7.5,8.0")
    page.evaluate("runPreflight()")
    expect(line).not_to_have_class("preflight warn")
    expect(line).to_contain_text("graphics memory")
    assert page.evaluate("document.getElementById('preflight').dataset.sameNode") == "1"

    # a take that fails: an alert dialog, described by the plain sentence
    page.locator("#scene").fill("the tree lights blink glitchall")
    rv.imagine()
    rv.modal.wait_for()
    expect(rv.modal).to_have_attribute("role", "alertdialog")
    expect(page.get_by_role("alertdialog", name="The take didn't develop.")).to_have_count(1)
    assert page.evaluate("document.getElementById(document.querySelector('.modal')"
                         ".getAttribute('aria-describedby')).textContent").startswith("Something went wrong making this take.")
    expect(rv.modal_button("Close")).to_be_focused()
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    expect(page.locator("#imagine")).to_be_focused()

    # one of two fails: the drawer says so in an alert
    page.locator('[data-takes="2"]').click()
    page.locator("#scene").fill("the tree lights blink failtake1")
    rv.imagine()
    rv.wait_takes(1)
    failed = rv.drawer.locator(".take-failed")
    expect(failed).to_have_attribute("role", "alert")
    expect(failed).to_contain_text("One take didn't develop.")


# ------------------------------------------------------------------ adding several photos


def test_adding_several_photos_with_the_keyboard_only(rv):
    page = rv.page
    tab_to(page, "#add-photo")
    with page.expect_file_chooser() as chooser:
        page.keyboard.press("Enter")
    assert chooser.value.is_multiple()
    chooser.value.set_files([
        file_payload("porch.jpg", jpeg((70, 80, 90))), file_payload("yard.jpg", jpeg((90, 80, 70))),
        file_payload("list.txt", b"milk, eggs", "text/plain"),
    ])

    # the asking card: a named dialog, focus in the caption field, Tab kept inside
    rv.modal.wait_for()
    expect(page.get_by_role("dialog", name="Add 3 photos to the shoebox?")).to_have_count(1)
    assert page.evaluate("document.getElementById(document.querySelector('.modal')"
                         ".getAttribute('aria-describedby')).textContent") \
        == "A caption is optional. It goes on every one of them."
    field = rv.modal.locator("#modal-input")
    expect(field).to_be_focused()
    assert page.evaluate("document.querySelector('#app').inert")
    audit(page, ["Add to the shoebox", "Not now"])
    page.keyboard.press("Tab")
    expect(rv.modal_button("Add to the shoebox")).to_be_focused()
    page.keyboard.press("Tab")
    expect(rv.modal_button("Not now")).to_be_focused()
    page.keyboard.press("Tab")
    expect(field).to_be_focused()

    # Escape backs out and focus returns to the tab; nothing was sent
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    expect_focus(page, "add-photo")
    assert rv.api("/api/photos") == []

    # again, this time typing a caption and pressing Enter in the field
    with page.expect_file_chooser() as chooser:
        page.keyboard.press("Space")
    chooser.value.set_files([
        file_payload("porch.jpg", jpeg((70, 80, 90))), file_payload("yard.jpg", jpeg((90, 80, 70))),
        file_payload("list.txt", b"milk, eggs", "text/plain"),
    ])
    expect(field).to_be_focused()
    page.keyboard.type("the old house")
    with page.expect_response(lambda r: r.url.endswith("/api/photos/bulk")):
        page.keyboard.press("Enter")

    # the summary is announced, and the card that explains is a dialog with focus on Close
    summary = "Added 2 photos. 1 couldn't be used."
    expect(page.locator('#toasts[role="status"][aria-live="polite"] #toast')).to_have_text(summary)
    expect(page.get_by_role("dialog", name="One couldn't be used")).to_have_count(1)
    assert page.evaluate("document.getElementById(document.querySelector('.modal')"
                         ".getAttribute('aria-describedby')).textContent") == summary
    expect(rv.modal.get_by_role("listitem")).to_have_count(1)
    expect(rv.modal_button("Close")).to_be_focused()
    audit(page, ["Close"])
    page.keyboard.press("Tab")
    expect(rv.modal_button("Close")).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(rv.modal_button("Close")).to_be_focused()
    page.keyboard.press("Enter")
    expect(rv.modal).to_have_count(0)

    # focus is back on the tab that started it, and the new prints are the next stops
    expect_focus(page, "add-photo")
    assert not page.evaluate("document.querySelector('#app').inert")
    expect(rv.prints).to_have_count(2)
    expect(rv.prints.locator(".caption")).to_have_text(["the old house", "the old house"])
    page.keyboard.press("Tab")
    expect_focus(page, "by-taken")
    page.keyboard.press("Tab")
    expect_focus(page, "backup")
    page.keyboard.press("Tab")
    expect_focus(page, "choose")     # CHOOSE SEVERAL, there once the shoebox holds two photos
    page.keyboard.press("Tab")
    assert focus_key(page).startswith("print:")


def test_a_long_list_of_unusable_files_opens_at_its_top(rv):
    page = rv.page
    rv.choose_files([(f"note-{i}.txt", b"words", "text/plain") for i in range(9)])
    rv.modal_button("Add to the shoebox").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("9 couldn't be used")
    # more rows than fit at a glance: focus is on the card itself, so reading starts at the
    # top and the arrow keys scroll it; Tab goes to Close
    expect(rv.modal).to_be_focused()
    expect(rv.modal.get_by_role("listitem")).to_have_count(9)
    page.keyboard.press("Tab")
    expect(rv.modal_button("Close")).to_be_focused()
    page.keyboard.press("Enter")
    expect(rv.toast).to_have_text("No photos were added. 9 couldn't be used.")
    expect_focus(page, "add-photo")


# ------------------------------------------------------------------ saving a copy


def test_save_a_copy_from_the_keyboard_and_a_tender_one_asks_first(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("mom's mother, 1967")
    rv.make_takes(pid, 1)
    rv.takes.first.click()
    page.locator("#keep").click()
    expect(rv.toast).to_have_text("Kept. The print is live — the original stays untouched.")
    set_tender(server, pid)
    rv.goto()
    with page.expect_response(lambda r: r.url.endswith(f"/api/photos/{pid}/faces")):
        rv.print_(pid).click()
        rv.modal_button("Open").click()
    page.locator("#preflight:not(:has-text('Checking'))").wait_for()
    asked = lambda: [u for u in rv.request_urls if "/export" in u]

    # the control is a real button in the row of quiet links, reached with Tab
    tab_to(page, "#save-copy")
    assert page.evaluate("document.activeElement.tagName") == "BUTTON"
    expect_focus(page, "save-copy")

    # tender: a deliberate step first, in the quiet-modal language; "Not now" is where focus lands
    page.keyboard.press("Enter")
    rv.modal.wait_for()
    tender = page.get_by_role("dialog", name="This one is marked tender.")
    expect(tender).to_have_count(1)
    expect(tender).to_have_accessible_description("A copy can travel further than the shoebox does. Save one deliberately?")
    expect(rv.modal_button("Not now")).to_be_focused()
    page.keyboard.press("Enter")
    expect(rv.modal).to_have_count(0)
    expect_focus(page, "save-copy")
    page.keyboard.press("Enter")
    rv.modal.wait_for()
    page.keyboard.press("Escape")                       # Escape is also "not now"
    expect(rv.modal).to_have_count(0)
    expect_focus(page, "save-copy")
    assert asked() == []

    # going ahead opens the choice of copy
    page.keyboard.press("Enter")
    rv.modal.wait_for()
    page.keyboard.press("Shift+Tab")
    expect(rv.modal_button("Save a copy")).to_be_focused()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name="Save a copy")
    expect(dialog).to_have_count(1)
    expect(dialog).to_have_attribute("aria-modal", "true")
    expect(dialog).to_have_accessible_description(
        "The copy says it was imagined from a photograph. You can leave the visible line off; "
        "the file still says so inside.")
    expect(rv.modal_button("Not now")).to_be_focused()   # the choice that does nothing
    audit(page, ["Show “imagined from a photograph” in the corner", "Video (MP4)", "Looping GIF", "Not now"])
    assert page.evaluate("document.getElementById('app').inert") is True

    # Tab stays inside the dialog and goes round it
    mark = rv.modal.locator("#copy-mark")
    page.keyboard.press("Tab")
    expect(mark).to_be_focused()
    expect(mark).to_have_accessible_description("A GIF always shows the line. It has nowhere else to say it.")
    page.keyboard.press("Shift+Tab")
    expect(rv.modal_button("Not now")).to_be_focused()
    page.keyboard.press("Tab")
    # the visible line is a toggle: Space turns it off and on, and says which
    expect(mark).to_have_attribute("aria-pressed", "true")
    page.keyboard.press("Space")
    expect(mark).to_have_attribute("aria-pressed", "false")
    expect(rv.modal).to_have_count(1)                    # toggling does not close the dialog
    page.keyboard.press("Enter")
    expect(mark).to_have_attribute("aria-pressed", "true")
    page.keyboard.press("Space")
    page.keyboard.press("Tab")
    expect(rv.modal_button("Video (MP4)")).to_be_focused()
    with page.expect_download() as got:
        page.keyboard.press("Enter")
    assert got.value.suggested_filename == "mom's mother, 1967.mp4"
    assert [u.split("/export")[1] for u in asked()] == ["?format=mp4&mark=0"]
    expect(rv.modal).to_have_count(0)
    expect_focus(page, "save-copy")                      # back on what opened it
    expect(rv.toast).to_have_text("The copy is ready. Inside, the file says it was imagined from a photograph.")
    assert page.evaluate("document.getElementById('app').inert") is False

    # Escape from the choice itself: asked about tender again next time, nothing downloaded
    page.keyboard.press("Enter")
    rv.modal.wait_for()
    page.keyboard.press("Shift+Tab")
    page.keyboard.press("Enter")
    expect(page.get_by_role("dialog", name="Save a copy")).to_have_count(1)
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    expect_focus(page, "save-copy")
    assert len(asked()) == 1


def test_a_photo_that_is_not_tender_goes_straight_to_the_choice(rv):
    page = rv.page
    pid = rv.upload("lake week")
    rv.make_takes(pid, 1)
    rv.takes.first.click()
    page.locator("#keep").click()
    expect(rv.toast).to_have_text("Kept. The print is live — the original stays untouched.")
    rv.open(pid)
    audit(page, ["How this was made".upper(), "SAVE A COPY", "DISCARD THE LIVE IMAGINING", "REMOVE FROM THE SHOEBOX"])
    page.locator("#save-copy").focus()
    page.keyboard.press("Enter")
    expect(page.get_by_role("dialog", name="Save a copy")).to_have_count(1)
    expect(page.get_by_role("dialog", name="This one is marked tender.")).to_have_count(0)
    page.keyboard.press("Enter")                         # Not now
    expect(rv.modal).to_have_count(0)
    expect_focus(page, "save-copy")



def test_set_aside_from_the_keyboard(rv):
    page, server = rv.page, rv.server
    ids = [rv.upload(f"print {i}", color=(50 * i, 80, 80)) for i in (1, 2)]
    for i in ids:
        assert page.request.delete(f"{server.url}/api/photos/{i}").ok
    page.reload()
    page.locator("#aside-door").focus()
    page.keyboard.press("Enter")
    expect(page.locator("h1")).to_have_text("Set aside")
    expect(page.locator('[data-k="top"]')).to_be_focused()
    audit(page, ["Back to the shoebox", "Bring back print 1", "Delete print 1 for good", "Bring back print 2",
                 "Delete print 2 for good", "DELETE ALL 2 FOR GOOD…"])
    page.locator("#lose-all").focus()
    page.keyboard.press("Enter")
    rv.modal.wait_for()
    audit(page, ["Keep them safe"])
    page.keyboard.press("Escape")
    expect(page.locator("#lose-all")).to_be_focused()
    page.locator(f'[data-bring="{ids[0]}"]').focus()
    page.keyboard.press("Enter")
    expect(page.locator(".aside-card")).to_have_count(1)
    expect(page.locator(f'[data-bring="{ids[1]}"]')).to_be_focused()   # on to the next one waiting
    page.locator("#aside-back").focus()
    page.keyboard.press("Enter")
    expect(page.locator("#aside-door")).to_be_focused()
