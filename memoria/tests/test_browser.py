"""End-to-end browser tests: the real page against the real backend, generation faked.

Each test gets its own server (tests/browser_server.py, a subprocess on a free port with
a throwaway MEMORIA_DATA) and its own browser context in headless Google Chrome. Nothing
touches the real data folder, a GPU, or the network: requests to anything but the local
server are answered empty, and must be for Google Fonts.

The module skips when Playwright, Chrome or an ffmpeg binary is missing.

Two things are sped up, and nothing else about the page is changed:
- the page's poll intervals (2 s batch poll, 3 s reconnect poll) run twenty times faster;
- the fake model takes a fraction of a second per take.
A take whose prompt contains "holdtake" waits at "generating 50%" until the test calls
server.release(), which is how the developing state is observed without sleeping. The
other marker words are listed in tests/browser_server.py.

Every test fails on an unexpected console error, uncaught page error, request to an
unexpected host, or traceback in the server log (see the `launch` fixture).

"""
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pytest

sync_api = pytest.importorskip(
    "playwright.sync_api", reason="Playwright is not installed (pip install -r requirements-dev.txt)")
expect = sync_api.expect

import browser_server  # noqa: E402  (tests/ is on sys.path; importing it starts nothing)

pytestmark = pytest.mark.browser

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TIMEOUT_MS = 6000
QUICK_MS = 800  # for an expectation a known bug keeps from ever coming true
FONT_HOSTS = ("https://fonts.googleapis.com/", "https://fonts.gstatic.com/")

# Run the page's short polling intervals 20x faster. The 15 s album refresh is left alone.
FAST_POLLING = """(() => {
  const real = window.setInterval;
  window.setInterval = (fn, ms, ...rest) => real(fn, ms && ms <= 5000 ? Math.max(50, ms / 20) : ms, ...rest);
})();"""

MOTION_SUFFIX = "Photorealistic, home-video feel."
NEGATIVE = "worst quality, distorted faces, extra limbs, warping, jump cuts, text, watermark"
GENERIC_SENTENCE = ("Something went wrong making this take. Try Imagine again; if it keeps "
                    "failing, restart Reverie.")
NO_KEY_SENTENCE = ("Restore needs a fal.ai account key and none is set up. "
                   "Add FAL_KEY to backend/.env and restart Reverie, or choose Sketch.")
# Text that only ever appears in the raw exceptions the fake model raises.
RAW_EXCEPTION_TEXT = ("CUDA", "OutOfVRAM", "out of memory while", "Tried to allocate", "Traceback",
                      "RuntimeError", "ValueError", "OSError", "Errno", "No space left", "torch.Size",
                      "shape mismatch", "Set FAL_KEY")


# SQLite commits after every job stage; on a RAM disk those don't wait for a real disk.
_TMP_ROOT = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None


def jpeg(color=(180, 120, 90), size=(64, 48)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


# ------------------------------------------------------------------ server


class Server:
    """One browser_server.py subprocess with its own temp data dir."""

    def __init__(self, sample_mp4: Path):
        """Starts the process and returns at once; wait_ready() blocks until it serves."""
        self.url = None
        self.tmp = Path(tempfile.mkdtemp(prefix="memoria-browser-", dir=_TMP_ROOT))
        self.data = self.tmp / "data"
        self.control = self.tmp / "control"
        self.control.mkdir()
        self.log_path = self.tmp / "server.log"
        env = dict(os.environ)
        env.pop("MEMORIA_NO_WORKER", None)  # conftest sets it for in-process tests; we want the worker
        for knob in ("OOM_STEP_DOWN", "MEMORIA_STALL_MINUTES", "MEMORIA_MAX_UPLOAD_MB"):
            env.pop(knob, None)             # the app's defaults, whatever the shell says
        env.update(
            MEMORIA_DATA=str(self.data), MEMORIA_TEST_CONTROL=str(self.control),
            MEMORIA_FAKE_MP4=str(sample_mp4),
            # pin everything backend/.env or the shell could otherwise change
            FAL_KEY="", VIDEO_BACKEND="local", NUM_STEPS="30", NUM_FRAMES="121",
            LTX_MODEL="Lightricks/LTX-Video", FAL_MODEL="fal-ai/wan-i2v",
            VRAM_BASE_GB="4.5", VRAM_GB_PER_TOKEN="0.0004", PYTHONUNBUFFERED="1",
            MEMORIA_ALLOWED_HOSTS="127.0.0.1,localhost",
        )
        self._log = open(self.log_path, "wb")
        try:
            self.proc = subprocess.Popen([sys.executable, str(HERE / "browser_server.py")], cwd=ROOT,
                                         env=env, stdout=self._log, stderr=subprocess.STDOUT)
        except BaseException:
            self._log.close()
            shutil.rmtree(self.tmp, ignore_errors=True)
            raise

    def wait_ready(self) -> "Server":
        if self.url is None:
            try:
                self.url = self._wait_until_serving()
            except BaseException:
                self.stop()
                raise
        return self

    def set_gpu(self, spec: str):
        """What the pre-flight check sees: "free,total" in GB, or "none"."""
        (self.control / "gpu").write_text(spec)

    def _wait_until_serving(self) -> str:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 30
        port_file = self.control / "port"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"test server exited with {self.proc.returncode}:\n{self.log()}")
            if port_file.exists():
                url = f"http://127.0.0.1:{port_file.read_text().strip()}"
                try:
                    with opener.open(url + "/api/photos", timeout=2) as r:
                        if r.status == 200:
                            return url
                except OSError:
                    pass
            time.sleep(0.02)  # startup only; tests themselves wait on the page
        raise RuntimeError(f"test server did not come up in 30 s:\n{self.log()}")

    def stop(self):
        """Kill outright: the data is throwaway, so there is nothing to shut down gracefully."""
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=10)
        finally:
            self._log.close()
            shutil.rmtree(self.tmp, ignore_errors=True)

    def log(self) -> str:
        self._log.flush()
        return self.log_path.read_text(errors="replace") if self.log_path.exists() else ""

    # --- what the fake model saw, and the switch that lets a held take finish
    def _jsonl(self, name: str) -> list[dict]:
        p = self.control / name
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

    def calls(self) -> list[dict]:
        return self._jsonl("calls.jsonl")

    def eras(self) -> list[dict]:
        return self._jsonl("eras.jsonl")

    def suggestions(self) -> list[dict]:
        return self._jsonl("suggest.jsonl")

    def release(self):
        (self.control / "release").touch()

    def hold_again(self):
        (self.control / "release").unlink(missing_ok=True)

    # --- the server's own files and database, read directly
    def rows(self, sql: str, params=()) -> list[sqlite3.Row]:
        conn = sqlite3.connect(self.data / "memoria.db", timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def original_path(self, photo_id: str) -> Path:
        return self.data / "originals" / self.rows("SELECT original FROM photos WHERE id=?", (photo_id,))[0]["original"]

    def clip_path(self, clip_id: str) -> Path:
        return self.data / "clips" / f"{clip_id}.mp4"

    def seed_faces(self, photo_id: str, boxes: list[dict]):
        """Face boxes as the /faces endpoint caches them (detection itself needs InsightFace)."""
        conn = sqlite3.connect(self.data / "memoria.db", timeout=5)
        with conn:
            for i, f in enumerate(boxes):
                conn.execute("INSERT INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)",
                             (photo_id, i, f["name"], f["l"], f["t"], f["w"], f["h"]))
        conn.close()


# ------------------------------------------------------------------ page driver


class Reverie:
    """The page, with the handful of gestures the tests repeat."""

    def __init__(self, page, server: Server):
        self.page, self.server = page, server
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self.blocked: list[str] = []
        self.allowed_console: list[re.Pattern] = []
        self.batch_urls: list[str] = []
        page.on("console", self._on_console)
        page.on("pageerror", lambda exc: self.page_errors.append(str(exc)))

    def _on_console(self, msg):
        if msg.type == "error":
            self.console_errors.append(f"{msg.text} @ {msg.location.get('url', '')}")

    def allow_console(self, pattern: str):
        """Declare a console error this test causes on purpose (a 4xx/5xx it provokes)."""
        self.allowed_console.append(re.compile(pattern))

    def unexpected_console_errors(self) -> list[str]:
        return [e for e in self.console_errors if not any(p.search(e) for p in self.allowed_console)]

    # --- locators
    @property
    def modal(self):
        return self.page.locator(".modal")

    @property
    def toast(self):
        return self.page.locator("#toast")

    @property
    def dev(self):
        return self.page.locator("#dev")

    @property
    def drawer(self):
        return self.page.locator(".drawer")

    @property
    def takes(self):
        return self.page.locator(".drawer .take")

    @property
    def prints(self):
        return self.page.locator(".print")

    @property
    def preflight(self):
        return self.page.locator("#preflight")

    def print_(self, photo_id: str):
        return self.page.locator(f'[data-print="{photo_id}"]')

    def modal_button(self, name: str):
        return self.modal.get_by_role("button", name=name, exact=True)

    # --- album
    def goto(self):
        self.page.goto(self.server.url + "/")
        expect(self.page.locator(".tagline")).to_have_text("the shoebox from the attic")

    def choose_file(self, name="photo.jpg", data: bytes | None = None, mime="image/jpeg"):
        self.page.set_input_files("#file-input", {"name": name, "mimeType": mime, "buffer": data or jpeg()})

    def upload(self, caption: str, color=(180, 120, 90), size=(64, 48)) -> str:
        with self.page.expect_response(
                lambda r: r.request.method == "POST" and "/api/photos?" in r.url) as info:
            self.choose_file(data=jpeg(color, size))
            self.modal.wait_for()
            expect(self.modal).to_contain_text("A caption for this one?")
            self.modal.locator("#modal-input").fill(caption)
            self.modal_button("Add to the shoebox").click()
        photo_id = info.value.json()["id"]
        self.print_(photo_id).wait_for()
        expect(self.print_(photo_id).locator(".caption")).to_have_text(caption)
        return photo_id

    def back_to_album(self):
        self.page.locator("#back").click()
        expect(self.page.locator(".tagline")).to_be_visible()

    # --- Direct this Memory
    def open(self, photo_id: str):
        with self.page.expect_response(lambda r: r.url.endswith(f"/api/photos/{photo_id}/faces")) as info:
            self.print_(photo_id).click()
        info.value.body()   # the faces answer has arrived (the page re-renders Direct with it)
        expect(self.page.locator(".direct-header")).to_contain_text("Direct this memory")
        self.page.locator("#preflight:not(:has-text('Checking'))").wait_for()

    def imagine(self) -> dict:
        """Press the primary button; returns the animate response (batch_id, clip_ids)."""
        with self.page.expect_response(lambda r: r.url.endswith("/animate")) as info:
            self.page.locator("#imagine").click()
        self.last_animate_request = info.value.request.post_data_json
        return info.value.json()

    def make_takes(self, photo_id: str, n=1, scene="the curtains stir") -> list[str]:
        """From the album to an open takes drawer with n finished takes. Returns their clip ids."""
        self.open(photo_id)
        self.page.locator("#scene").fill(scene)
        if n != 1:
            self.page.locator(f'[data-takes="{n}"]').click()
        batch = self.imagine()
        self.wait_takes(n)
        assert self.take_ids() == batch["clip_ids"]
        return batch["clip_ids"]

    # Playwright's expect() re-checks at growing intervals (100 ms, 250 ms, 500 ms, 1 s...), so
    # for the transitions every test goes through, wait in the page first, then assert.
    def wait_takes(self, n: int):
        self.takes.nth(n - 1).wait_for()
        expect(self.takes).to_have_count(n)

    def wait_developing(self, text="GENERATING 50%"):
        self.page.locator("#dev .dev-detail", has_text=text).wait_for()

    def take_ids(self) -> list[str]:
        srcs = self.takes.locator("video").evaluate_all("vs => vs.map(v => v.getAttribute('src'))")
        return [re.fullmatch(r"/media/clips/(\w+)\.mp4", s).group(1) for s in srcs]

    def recipe(self) -> dict:
        """The rows of the open recipe modal, e.g. {"PROMPT": ..., "SEED": ...}."""
        return self.modal.locator("dl.recipe").evaluate(
            "dl => Object.fromEntries([...dl.querySelectorAll('dt')].map("
            "dt => [dt.textContent, dt.nextElementSibling.textContent]))")

    def assert_no_raw_exception_text(self):
        text = self.page.locator("body").inner_text()
        for needle in RAW_EXCEPTION_TEXT:
            assert needle not in text, f"raw exception text {needle!r} is visible in the page"

    def api(self, path: str):
        r = self.page.request.get(self.server.url + path)
        assert r.ok, f"GET {path} -> {r.status}"
        return r.json()


# ------------------------------------------------------------------ fixtures


@pytest.fixture(scope="module")
def chrome():
    try:
        pw = sync_api.sync_playwright().start()
    except Exception as exc:
        pytest.skip(f"Playwright could not start: {str(exc).splitlines()[0]}")
    try:
        browser = pw.chromium.launch(channel="chrome", headless=True)
    except Exception as exc:
        pw.stop()
        pytest.skip(f"Google Chrome is not available: {str(exc).splitlines()[0]}")
    try:
        yield browser
    finally:
        browser.close()
        pw.stop()


@pytest.fixture(scope="module")
def sample_mp4():
    tmp = Path(tempfile.mkdtemp(prefix="memoria-browser-mp4-"))
    try:
        try:
            path = browser_server.make_sample_mp4(tmp / "sample.mp4")
        except Exception as exc:
            pytest.skip(f"no usable ffmpeg to make the stand-in clip: {exc}")
        yield path
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class ServerPool:
    """Hands out a fresh server per test, and keeps the next one starting in the
    background meanwhile so tests don't each wait for a Python process to boot."""

    def __init__(self, sample_mp4: Path):
        self.sample_mp4 = sample_mp4
        self.spare: Server | None = Server(sample_mp4)

    def take(self) -> Server:
        server, self.spare = self.spare or Server(self.sample_mp4), None
        ready = server.wait_ready()
        self.spare = Server(self.sample_mp4)
        return ready

    def close(self):
        if self.spare:
            self.spare.stop()
            self.spare = None


@pytest.fixture(scope="module")
def servers(chrome, sample_mp4):
    pool = ServerPool(sample_mp4)
    try:
        yield pool
    finally:
        pool.close()


@pytest.fixture()
def launch(chrome, servers):
    """launch(gpu="free,total" | "none") -> a Reverie page on its own fresh server.

    Teardown always closes the context and kills the server, then fails the test if the
    page logged an unexpected error, reached for an unexpected host, or the server logged
    a traceback."""
    started: list[tuple[Reverie, object]] = []

    def _launch(gpu="7.5,8.0") -> Reverie:
        server = servers.take()
        try:
            server.set_gpu(gpu)
            context = chrome.new_context(viewport={"width": 1380, "height": 900})
        except BaseException:
            server.stop()
            raise
        rv = Reverie(context.new_page(), server)
        started.append((rv, context))
        context.set_default_timeout(TIMEOUT_MS)
        context.add_init_script(FAST_POLLING)

        def block(r):  # no network: anything not for the local server is answered empty
            rv.blocked.append(r.request.url)
            r.fulfill(status=200, content_type="text/css", body="")

        context.route(re.compile(rf"^(?!{re.escape(server.url)}/)"), block)
        rv.page.on("request", lambda r: rv.batch_urls.append(r.url) if "/api/batches/" in r.url else None)
        rv.goto()
        return rv

    expect.set_options(timeout=TIMEOUT_MS)
    problems = []
    try:
        yield _launch
    finally:
        for rv, context in started:
            try:
                context.close()
                log = rv.server.log()
            finally:
                rv.server.stop()
            if rv.unexpected_console_errors():
                problems.append(f"console errors: {rv.unexpected_console_errors()}")
            if rv.page_errors:
                problems.append(f"uncaught page errors: {rv.page_errors}")
            strays = [u for u in rv.blocked if not u.startswith(FONT_HOSTS)]
            if strays:
                problems.append(f"requests to unexpected hosts: {strays}")
            if "Traceback" in log:
                problems.append(f"server traceback:\n{log}")
    assert not problems, "\n".join(problems)


@pytest.fixture()
def rv(launch) -> Reverie:
    return launch()


# ------------------------------------------------------------------ 1. album and upload


def test_empty_album_then_upload_adds_a_print(rv):
    page, server = rv.page, rv.server
    expect(page.locator(".wordmark")).to_have_text("Reverie.")
    expect(page.locator(".empty")).to_have_text("The tray is empty. Add a photo and watch the memory develop.")
    expect(page.locator(".tab")).to_have_text(["EVERYTHING", "+ ADD A PHOTO"])
    expect(rv.prints).to_have_count(0)
    # the page asked for its fonts and nothing else outside the server; none of it left the machine
    assert rv.blocked and all(u.startswith(FONT_HOSTS) for u in rv.blocked)

    data = jpeg((40, 90, 160))
    with page.expect_response(lambda r: r.request.method == "POST" and "/api/photos?" in r.url) as info:
        rv.choose_file(name="train-set.jpg", data=data)
        rv.modal.wait_for()
        expect(rv.modal.locator(".modal-title")).to_have_text("A caption for this one?")
        expect(rv.modal.locator("#modal-input")).to_be_focused()
        rv.modal.locator("#modal-input").fill("the year of the train set")
        rv.modal_button("Add to the shoebox").click()
    photo_id = info.value.json()["id"]

    expect(rv.modal).to_have_count(0)
    expect(page.locator(".empty")).to_have_count(0)
    expect(rv.prints).to_have_count(1)
    card = rv.print_(photo_id)
    expect(card.locator(".caption")).to_have_text("the year of the train set")
    expect(card.locator(".tape")).to_have_text(re.compile(r"^[A-Z]{3} '\d\d$"))
    expect(card.locator(".badge")).to_have_count(0)   # a photo without a clip is just a photo
    expect(card.locator("video")).to_have_count(0)
    page.wait_for_function(
        "id => { const i = document.querySelector(`[data-print='${id}'] img`);"
        " return i && i.complete && i.naturalWidth === 64; }", arg=photo_id)

    # the original is stored byte-for-byte and read-only
    original = server.original_path(photo_id)
    assert original.read_bytes() == data
    assert original.stat().st_mode & 0o222 == 0

    # Skip uploads without a caption
    with page.expect_response(lambda r: r.request.method == "POST" and "/api/photos?" in r.url):
        rv.choose_file(data=jpeg((10, 200, 10)))
        rv.modal_button("Skip").click()
    expect(rv.prints).to_have_count(2)
    expect(rv.prints.first.locator(".caption")).to_have_text("")       # newest first
    expect(rv.prints.first.locator("img")).to_have_attribute("alt", "photo")
    expect(rv.prints.nth(1).locator(".caption")).to_have_text("the year of the train set")

    # clicking outside the caption card cancels: nothing is uploaded
    rv.choose_file(data=jpeg((200, 10, 10)))
    expect(rv.modal).to_be_visible()
    page.locator(".modal-scrim").click(position={"x": 8, "y": 8})
    expect(rv.modal).to_have_count(0)
    assert len(rv.api("/api/photos")) == 2
    expect(rv.prints).to_have_count(2)


def test_upload_of_a_non_photo_is_refused_in_plain_words(rv):
    rv.allow_console(r"status of 400 .*/api/photos\?")
    rv.choose_file(name="notes.txt", data=b"not a photo", mime="text/plain")
    rv.modal_button("Skip").click()
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP.")
    expect(rv.prints).to_have_count(0)

    # a photo's name on something that isn't one is refused the same way, and nothing is stored
    rv.choose_file(name="holiday.jpg", data=b"GIF89a this is not really a jpeg")
    rv.modal.locator("#modal-input").fill("holiday")
    with rv.page.expect_response(lambda r: r.request.method == "POST" and "/api/photos?" in r.url) as info:
        rv.modal_button("Add to the shoebox").click()
    assert info.value.status == 400
    assert info.value.json()["detail"] == "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP."
    expect(rv.toast).to_have_text("That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP.")
    expect(rv.prints).to_have_count(0)
    expect(rv.page.locator(".empty")).to_be_visible()
    assert rv.server.rows("SELECT COUNT(*) AS n FROM photos")[0]["n"] == 0
    assert not [f for f in (rv.server.data / "originals").rglob("*") if f.is_file()]


# ------------------------------------------------------------------ 2. Direct this Memory


def test_direct_a_memory_from_scene_to_takes_drawer(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("the year of the train set")
    rv.open(pid)

    expect(page.locator(".direct-header")).to_contain_text("the year of the train set")
    expect(page.locator(".paper-foot")).to_contain_text("the original is never modified")
    expect(page.locator(".hint-card")).to_contain_text("Tap a face in the photo")
    expect(page.locator(".face")).to_have_count(0)  # no InsightFace: scene-only directing
    stamp = page.locator(".paper-foot span").first
    expect(page.locator(".era-card.on")).to_contain_text("90s camcorder")
    expect(stamp).to_have_text(re.compile(r"^90S CAMCORDER · [A-Z]{3} '\d\d$"))
    expect(page.locator(".engine-card.on")).to_contain_text("Sketch")
    expect(page.locator("#imagine")).to_have_text("Imagine it — Sketch")
    expect(page.locator(".chip.on")).to_have_text(["1 take", "5 seconds", "Standard size"])
    expect(rv.preflight).to_have_text(
        "1 take at these settings needs about 6.6 GB of graphics memory; "
        "you have 7.5 GB free of 8.0 GB. Expect about 4 minutes in all.")
    expect(rv.preflight).not_to_have_class(re.compile("warn"))

    # scene, then era and occasion pack; the scene survives the re-renders
    page.locator("#scene").fill("Snow starts falling outside the window, holdtake")
    page.locator('[data-era="Kodachrome 60s–70s"]').click()
    expect(page.locator(".era-card.on")).to_have_count(1)
    expect(page.locator(".era-card.on")).to_contain_text("Kodachrome 60s–70s")
    expect(stamp).to_have_text("KODACHROME 60S–70S")
    expect(page.locator(".direct-photo")).to_have_attribute("style", re.compile(r"sepia\(\.45\)"))
    page.locator('[data-occ="Christmas morning"]').click()
    expect(page.locator(".chip.on[data-occ]")).to_have_text(["Christmas morning"])
    expect(page.get_by_text("Motion like unwrapping and twinkling lights · fire crackle, paper rustle, "
                            "distant carols")).to_be_visible()
    expect(page.locator("#scene")).to_have_value("Snow starts falling outside the window, holdtake")

    # how many takes, and what the pre-flight line says about them
    page.locator('[data-takes="2"]').click()
    expect(page.locator(".chip.on[data-takes]")).to_have_text(["2 takes"])
    expect(rv.preflight).to_have_text(
        "2 takes at these settings need about 6.6 GB of graphics memory each (they're made one "
        "at a time); you have 7.5 GB free of 8.0 GB. Expect about 8 minutes in all.")

    batch = rv.imagine()
    assert len(batch["clip_ids"]) == 2
    assert rv.last_animate_request == {
        "scene": "Snow starts falling outside the window, holdtake", "directions": [],
        "occasion": "Christmas morning", "era": "Kodachrome 60s–70s",
        "engine": "sketch", "takes": 2, "size": "standard", "seconds": 5, "photo_id": pid}

    # developing: the first take is held at 50%, the second waits its turn
    rv.dev.wait_for()
    expect(rv.dev).to_be_visible()
    rv.wait_developing()
    expect(rv.dev.locator(".dev-detail")).to_contain_text(re.compile(r"TAKE 1 OF 2 · GENERATING 50% · ABOUT \d+ MIN LEFT"))
    expect(rv.dev.locator(".dev-stage")).to_contain_text("Imagining motion…")
    expect(rv.dev.locator("#dev-close")).to_have_text("CLOSE — IT KEEPS DEVELOPING")
    expect(rv.dev.locator(".dev-photo img")).to_have_attribute("src", re.compile(r"^/media/originals/"))
    expect(rv.drawer).to_have_count(0)
    assert [t["status"] for t in rv.api(f"/api/batches/{batch['batch_id']}")["takes"]] == ["generating", "queued"]

    server.release()
    rv.drawer.wait_for()
    expect(rv.drawer).to_be_visible()
    expect(rv.dev).to_have_count(0)
    expect(rv.drawer).to_contain_text("The takes")
    expect(rv.drawer).to_contain_text("two imaginings of the moment")
    expect(rv.drawer).to_contain_text("nothing is kept until one feels right · the original stays untouched")
    rv.wait_takes(2)
    expect(rv.takes.locator(".take-label")).to_have_text(["TAKE 01", "TAKE 02"])
    expect(rv.takes.locator(".take-pick")).to_contain_text(["preview on hover · tap to choose"] * 2)
    expect(page.locator("#keep")).to_have_text("Choose a take first")
    expect(rv.drawer.locator(".take-failed")).to_have_count(0)
    assert rv.take_ids() == batch["clip_ids"]
    # the clips are really served and really video
    page.wait_for_function(
        "() => [...document.querySelectorAll('.drawer video')].every(v => v.readyState >= 1 && v.videoWidth === 64)")

    # what the model was given: scene + occasion motion + era look + the motion suffix
    calls = server.calls()
    assert len(calls) == 2
    for call in calls:
        assert call["prompt"].startswith(
            "Snow starts falling outside the window, holdtake. gentle unwrapping motion, twinkling "
            "tree lights. warm Kodachrome slide film look, deep grain. The scene continues naturally")
        assert call["prompt"].endswith(MOTION_SUFFIX)
        assert call["exact"] is True and call["backend"] == "local"
        assert call["negative_prompt"] == NEGATIVE
        assert call["image_path"] == str(server.original_path(pid))
        assert (call["settings"]["width"], call["settings"]["height"], call["settings"]["num_frames"]) == (704, 480, 121)
    assert calls[0]["seed"] != calls[1]["seed"]
    assert [e["era"] for e in server.eras()] == ["Kodachrome 60s–70s"] * 2
    assert [Path(e["clip_path"]).name.split(".")[0] for e in server.eras()] == batch["clip_ids"]

    # closing the drawer keeps the takes; nothing was kept, so the print is still a still
    page.locator("#close-drawer").click()
    expect(rv.drawer).to_have_count(0)
    rv.back_to_album()
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)
    expect(page.locator(".tab[data-tab]")).to_have_text(["EVERYTHING", "CHRISTMAS MORNING"])


def test_closing_the_developing_overlay_keeps_developing(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("lake week")
    rv.open(pid)
    page.locator("#scene").fill("a wave from the dock, holdtake")
    batch = rv.imagine()
    rv.wait_developing()
    expect(rv.dev.locator(".dev-detail")).to_contain_text("TAKE 1 OF 1 · GENERATING 50%")

    rv.dev.locator("#dev-close").click()
    expect(rv.dev).to_have_count(0)
    expect(page.locator(".tagline")).to_be_visible()
    expect(rv.print_(pid).locator(".badge")).to_have_text("DEVELOPING…")

    # a photo can't be removed while its take is being made; the page says so and nothing is lost
    rv.allow_console(rf"status of 400 .*/api/photos/{pid}$")
    rv.open(pid)
    expect(rv.dev).to_have_count(0)
    page.locator("#remove-photo").click()
    rv.modal_button("Remove").click()
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Could not remove: A take of this photo is still being made. "
                                  "Wait for it to finish, then remove the photo.")
    expect(page.locator(".direct-header")).to_contain_text("Direct this memory")

    # reopening the print reconnected to the batch: the drawer opens when the take is done
    server.release()
    rv.wait_takes(1)
    expect(rv.drawer).to_contain_text("one imagining of the moment")
    assert rv.take_ids() == batch["clip_ids"]

    # and a finished, unkept batch comes back when the print is opened again later
    rv.back_to_album()
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)
    rv.open(pid)
    rv.wait_takes(1)
    assert rv.take_ids() == batch["clip_ids"]


def test_album_print_stops_saying_developing_when_the_batch_finishes(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("wrigley with dad")
    rv.open(pid)
    page.locator("#scene").fill("the crowd stands, holdtake")
    rv.imagine()
    rv.wait_developing()
    expect(rv.dev.locator(".dev-detail")).to_contain_text("GENERATING 50%")
    rv.dev.locator("#dev-close").click()
    expect(rv.print_(pid).locator(".badge")).to_have_text("DEVELOPING…")
    server.release()
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)
    expect(rv.drawer).to_have_count(0)  # the album has no drawer; the takes wait in the print


def test_stop_making_this_cancels_the_batch(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("second thoughts")
    rv.open(pid)
    page.locator('[data-takes="2"]').click()
    page.locator("#scene").fill("a long pan, holdtake")
    batch = rv.imagine()
    rv.wait_developing()
    stop = rv.dev.locator("#dev-stop")
    expect(stop).to_have_text("STOP MAKING THIS")
    with page.expect_response(lambda r: r.url.endswith(f"/api/batches/{batch['batch_id']}/cancel")) as info:
        stop.click()
    # the take being made stops at its next progress report; the one waiting stops at once
    assert info.value.json() == {"ok": True, "cancelled": batch["clip_ids"][1:], "stopping": batch["clip_ids"][:1]}

    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Stopped. Nothing was made, and the photo is unchanged.")
    expect(rv.dev).to_have_count(0)
    expect(rv.drawer).to_have_count(0)
    expect(rv.modal).to_have_count(0)             # stopping is not a failure
    assert [r["status"] for r in server.rows("SELECT status FROM clips ORDER BY created_at, rowid")] == ["cancelled"] * 2
    assert not list((server.data / "clips").iterdir())   # nothing half-made is left behind
    assert len(server.calls()) == 1               # the waiting take never reached the model

    # Direct is usable again, and the print is still just a photo
    expect(page.locator("#scene")).to_have_value("a long pan, holdtake")
    rv.back_to_album()
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)
    rv.open(pid)
    expect(rv.drawer).to_have_count(0)


def test_a_take_that_stops_reporting_is_called_out_and_can_be_stopped(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("stuck in the tray")
    rv.open(pid)
    page.locator("#scene").fill("stalltake")      # the fake goes silent at 50%
    rv.imagine()
    rv.wait_developing("TAKING MUCH LONGER THAN USUAL — STOP IT, OR RESTART REVERIE IF IT STAYS STUCK")
    expect(rv.dev.locator(".dev-detail")).to_contain_text("TAKE 1 OF 1 · GENERATING 50%")
    with page.expect_response(lambda r: r.url.endswith("/cancel")):
        rv.dev.locator("#dev-stop").click()
    expect(rv.dev).to_be_visible()                # still stuck: a stop lands at the next progress report
    server.release()                              # the model comes back, and the stop request lands
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Stopped. Nothing was made, and the photo is unchanged.")
    expect(rv.dev).to_have_count(0)
    assert [r["status"] for r in server.rows("SELECT status FROM clips")] == ["cancelled"]
    assert not list((server.data / "clips").iterdir())


def test_stopping_a_stuck_take_is_acknowledged(rv):
    page = rv.page
    rv.open(rv.upload("stuck in the tray"))
    page.locator("#scene").fill("stalltake")
    rv.imagine()
    rv.wait_developing("TAKING MUCH LONGER THAN USUAL")
    with page.expect_response(lambda r: r.url.endswith("/cancel")):
        rv.dev.locator("#dev-stop").click()
    expect(rv.dev.locator(".dev-detail")).to_contain_text("STOPPING…", timeout=QUICK_MS)


def test_takes_do_not_open_on_another_photos_direct_screen(rv):
    page, server = rv.page, rv.server
    pid_a = rv.upload("photo A", color=(200, 60, 60))
    pid_b = rv.upload("photo B", color=(60, 60, 200))
    rv.open(pid_a)
    page.locator("#scene").fill("a slow turn, holdtake")
    batch = rv.imagine()
    rv.wait_developing()
    rv.dev.locator("#dev-close").click()          # back to the album; A keeps developing
    rv.open(pid_b)                                # look at a different photo meanwhile
    expect(page.locator(".direct-header")).to_contain_text("photo B")
    server.release()
    page.wait_for_function(
        "async id => (await (await fetch(`/api/batches/${id}`)).json()).takes.every(t => t.status === 'done')",
        arg=batch["batch_id"], polling=50)
    # A's take is done. The page polls every 100 ms here: give it ten polls to get this wrong.
    with pytest.raises(sync_api.TimeoutError):
        rv.drawer.wait_for(timeout=1000)          # A's takes don't belong on B's screen
    expect(page.locator(".direct-header")).to_contain_text("photo B")


def test_scene_suggestion_fills_the_scene_box(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("first day of school")
    rv.open(pid)
    page.locator('[data-era="Faded 80s print"]').click()
    expect(page.locator("#suggest")).to_have_text("SUGGEST ONE")
    page.locator("#suggest").click()
    expect(page.locator("#scene")).to_have_value(browser_server.SUGGESTION)
    expect(page.locator("#suggest")).to_have_text("SUGGEST ANOTHER")
    assert server.suggestions() == [
        {"image_path": str(server.original_path(pid)), "occasion": None, "era": "Faded 80s print"}]

    # the suggestion is what gets sent when the button is pressed
    rv.imagine()
    rv.wait_takes(1)
    assert server.calls()[0]["prompt"].startswith(browser_server.SUGGESTION.rstrip(".") + ". faded 1980s print")
    page.locator("#close-drawer").click()

    # helper unreachable (the fake refuses for the Ballgame pack): a sentence, and the scene is kept
    rv.allow_console(r"status of 503 .*/suggest$")
    page.locator('[data-occ="Ballgame"]').click()
    page.locator("#suggest").click()
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Couldn't reach the photo-reading helper (Ollama). "
                                  "Check that Ollama is running, then try again.")
    expect(page.locator("#scene")).to_have_value(browser_server.SUGGESTION)
    expect(page.locator("#suggest")).to_have_text("SUGGEST ANOTHER")


def test_tapping_faces_directs_people(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("christmas morning")
    server.seed_faces(pid, [
        {"name": "Person 1", "l": 10, "t": 15, "w": 16, "h": 22},
        {"name": "Person 2", "l": 42, "t": 20, "w": 16, "h": 22},
        {"name": "Person 3", "l": 72, "t": 18, "w": 16, "h": 22},
    ])
    rv.open(pid)
    faces = page.locator(".face")
    expect(faces).to_have_count(3)
    expect(faces.locator(".face-chip")).to_have_text(["Person 1", "Person 2", "Person 3"])

    faces.nth(0).click()
    expect(page.locator(".face.on")).to_have_count(1)
    expect(page.locator(".hint-card")).to_have_count(0)
    cards = page.locator(".person-card")
    expect(cards).to_have_count(1)
    expect(cards.first).to_contain_text("What does Person 1 do next?")
    cards.first.locator('[data-dir-field="action"]').fill("looks up and waves")
    cards.first.locator('[data-dir-field="line"]').fill("Merry Christmas")

    faces.nth(1).click()
    expect(cards).to_have_count(2)
    cards.nth(1).locator('[data-dir-field="action"]').fill("laughs")
    # what was typed for the first person survives the re-render
    expect(cards.first.locator('[data-dir-field="action"]')).to_have_value("looks up and waves")
    expect(cards.first.locator('[data-dir-field="line"]')).to_have_value("Merry Christmas")

    # Sketch directs two people at most
    faces.nth(2).click()
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Sketch can direct two people at most — try Restore for more.")
    expect(cards).to_have_count(2)
    expect(page.locator(".face.on")).to_have_count(2)

    # CLEAR drops a person; tapping a selected face does too
    cards.nth(1).locator("[data-close-person]").click()
    expect(cards).to_have_count(1)
    faces.nth(2).click()
    expect(cards).to_have_count(2)
    faces.nth(2).click()
    expect(cards).to_have_count(1)
    expect(cards.first).to_contain_text("Person 1")

    page.locator("#scene").fill("the tree lights blink")
    rv.imagine()
    assert rv.last_animate_request["directions"] == [
        {"name": "Person 1", "action": "looks up and waves", "line": "Merry Christmas"}]
    rv.wait_takes(1)
    assert server.calls()[0]["prompt"].startswith(
        'Person 1 looks up and waves. Person 1 says "Merry Christmas". the tree lights blink. ')


# ------------------------------------------------------------------ pre-flight


def test_preflight_line_follows_the_settings_on_a_tight_gpu(launch):
    rv = launch(gpu="6.0,8.0")
    page = rv.page
    rv.open(rv.upload("tight fit"))
    expect(rv.preflight).to_have_class(re.compile(r"\bwarn\b"))
    expect(rv.preflight).to_have_text(
        "1 take at these settings needs about 6.6 GB of graphics memory; you have 6.0 GB free of "
        "8.0 GB. It will probably run out. Close other apps that use the graphics card, or pick a "
        "3-second clip or the small size.")
    page.locator('[data-seconds="3"]').click()
    expect(rv.preflight).to_contain_text("needs about 5.8 GB")
    expect(rv.preflight).to_contain_text("Expect about 4 minutes in all.")
    expect(rv.preflight).not_to_have_class(re.compile(r"\bwarn\b"))
    page.locator('[data-seconds="5"]').click()
    page.locator('[data-size="small"]').click()
    expect(rv.preflight).to_contain_text("needs about 5.6 GB")
    expect(rv.preflight).not_to_have_class(re.compile(r"\bwarn\b"))
    page.locator('[data-takes="3"]').click()
    expect(rv.preflight).to_contain_text("3 takes at these settings need about 5.6 GB of graphics memory each")
    expect(rv.preflight).to_contain_text("Expect about 12 minutes in all.")


def test_preflight_line_without_a_gpu_and_for_restore_without_a_key(launch):
    rv = launch(gpu="none")
    page = rv.page
    rv.open(rv.upload("no card here"))
    expect(rv.preflight).to_have_class(re.compile(r"\bwarn\b"))
    expect(rv.preflight).to_have_text("Sketch needs an NVIDIA graphics card and none was found. "
                                      "Choose Restore to make it in the cloud instead.")
    page.locator('[data-engine="restore"]').click()
    expect(page.locator(".engine-card.on")).to_contain_text("Restore")
    expect(page.locator("#imagine")).to_have_text("Imagine it — Restore")
    expect(page.locator(".chip.on[data-takes]")).to_have_text(["3 takes"])   # Restore defaults to three
    expect(page.locator("[data-seconds], [data-size]")).to_have_count(0)     # local-only settings
    expect(rv.preflight).to_have_text(NO_KEY_SENTENCE)
    expect(rv.preflight).to_have_class(re.compile(r"\bwarn\b"))


def test_imagine_asks_before_starting_a_batch_the_preflight_says_wont_fit(launch):
    rv = launch(gpu="6.0,8.0")
    page, server = rv.page, rv.server
    rv.open(rv.upload("tight fit"))
    expect(rv.preflight).to_have_class(re.compile(r"\bwarn\b"))
    page.locator("#scene").fill("the kettle steams")

    page.locator("#imagine").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("This may not work.", timeout=QUICK_MS)
    expect(rv.modal).to_contain_text("It will probably run out.")
    rv.modal_button("Change settings").click()
    expect(rv.modal).to_have_count(0)
    expect(rv.dev).to_have_count(0)
    assert server.rows("SELECT COUNT(*) AS n FROM clips")[0]["n"] == 0   # nothing was queued

    page.locator("#imagine").click()
    rv.modal_button("Try anyway").click()
    rv.wait_takes(1)


def test_imagine_again_asks_before_a_batch_the_preflight_says_wont_work(rv):
    """The pre-flight confirmation, reached from the drawer's Imagine again (which does ask):
    Restore with no fal.ai key. Change settings starts nothing; Try anyway fails in plain words."""
    page, server = rv.page, rv.server
    pid = rv.upload("for the keepers")
    rv.open(pid)
    page.locator("#scene").fill("he tips his cap")
    rv.imagine()                                          # a Sketch take, so there is a drawer
    rv.wait_takes(1)
    page.locator("#close-drawer").click()
    page.locator('[data-engine="restore"]').click()
    page.locator('[data-takes="2"]').click()
    expect(rv.preflight).to_have_text(NO_KEY_SENTENCE)
    rv.back_to_album()
    rv.open(pid)                                          # the unkept batch reopens the drawer
    rv.wait_takes(1)

    page.locator("#reroll").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("This may not work.")
    expect(rv.modal).to_contain_text(NO_KEY_SENTENCE)
    rv.modal_button("Change settings").click()
    expect(rv.modal).to_have_count(0)
    expect(rv.dev).to_have_count(0)
    assert len(server.calls()) == 1                       # nothing new was started
    assert server.rows("SELECT COUNT(*) AS n FROM clips")[0]["n"] == 1

    rv.back_to_album()
    rv.open(pid)
    rv.wait_takes(1)
    with page.expect_response(lambda r: r.url.endswith("/animate")) as info:
        page.locator("#reroll").click()
        rv.modal_button("Try anyway").click()
    assert info.value.request.post_data_json["engine"] == "restore"
    page.locator(".modal-title", has_text="None of the takes developed.").wait_for()
    expect(rv.modal).to_contain_text(NO_KEY_SENTENCE)
    rv.assert_no_raw_exception_text()
    assert [(c["backend"], c["settings"]["model"]) for c in server.calls()[1:]] == [("fal", "fal-ai/wan-i2v")] * 2
    assert {r["error_detail"] for r in server.rows("SELECT error_detail FROM clips WHERE status='failed'")} == {
        "RuntimeError: Set FAL_KEY to use the cloud backend."}
    rv.modal_button("Close").click()
    expect(rv.modal).to_have_count(0)
    rv.assert_no_raw_exception_text()


# ------------------------------------------------------------------ 3. keep and discard


def test_keep_a_take_and_the_print_goes_live(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("five whole candles")
    other = rv.upload("no occasion yet", color=(20, 120, 60))
    rv.open(pid)
    page.locator('[data-occ="Birthday"]').click()
    page.locator('[data-takes="2"]').click()
    page.locator("#scene").fill("she blows out the candles")
    batch = rv.imagine()
    rv.wait_takes(2)

    # nothing is kept until a take is chosen
    keep = page.locator("#keep")
    expect(keep).to_have_text("Choose a take first")
    keep.click()
    rv.drawer.wait_for()
    expect(rv.drawer).to_be_visible()
    rv.takes.nth(1).click()
    expect(page.locator(".take.on .take-label")).to_have_text("TAKE 02")
    expect(page.locator(".take.on .take-pick")).to_contain_text("✓ this one feels right")
    expect(keep).to_have_text("Keep this imagining")
    expect(keep).to_have_class(re.compile(r"\bready\b"))
    rv.takes.nth(0).click()                       # changing one's mind moves the choice
    expect(page.locator(".take.on .take-label")).to_have_text("TAKE 01")
    rv.takes.nth(1).click()

    keep.click()
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Kept. The print is live — the original stays untouched.")
    expect(rv.drawer).to_have_count(0)
    kept_url = f"/media/clips/{batch['clip_ids'][1]}.mp4"
    card = rv.print_(pid)
    expect(card.locator(".badge.live")).to_contain_text("LIVE")
    expect(card.locator("video")).to_have_attribute("src", kept_url)
    expect(rv.print_(other).locator(".badge")).to_have_count(0)
    expect(rv.print_(other).locator("video")).to_have_count(0)
    photo = next(p for p in rv.api("/api/photos") if p["id"] == pid)
    assert photo["kept_clip"]["id"] == batch["clip_ids"][1]
    assert [bool(r["kept"]) for r in server.rows(
        "SELECT kept FROM clips WHERE batch_id=? ORDER BY created_at", (batch["batch_id"],))] == [False, True]

    # hovering a live print plays the kept clip
    card.hover()
    expect(card.locator("video")).to_have_class(re.compile(r"\bplaying\b"))
    page.wait_for_function("id => document.querySelector(`[data-print='${id}'] video`).readyState >= 1", arg=pid)

    # the occasion becomes an album tab that filters the tray
    expect(page.locator(".tab[data-tab]")).to_have_text(["EVERYTHING", "BIRTHDAY"])
    page.locator('.tab[data-tab="BIRTHDAY"]').click()
    expect(page.locator(".tab.active")).to_have_text("BIRTHDAY")
    expect(rv.prints).to_have_count(1)
    expect(rv.print_(pid)).to_be_visible()
    page.locator('.tab[data-tab="EVERYTHING"]').click()
    expect(rv.prints).to_have_count(2)

    # a kept print opens straight to Direct, with its recipe and discard links and no drawer
    rv.open(pid)
    expect(page.locator("#kept-recipe")).to_have_text("HOW THIS WAS MADE")
    expect(page.locator("#discard-kept")).to_have_text("DISCARD THE LIVE IMAGINING")
    expect(page.locator(".chip.on[data-occ]")).to_have_text(["Birthday"])
    expect(rv.drawer).to_have_count(0)

    # discarding the live imagining: asks first, then the print is a still again
    page.locator("#discard-kept").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Discard the live imagining?")
    expect(rv.modal).to_contain_text("The print goes back to a still. The original photo stays.")
    rv.modal_button("Keep it").click()
    expect(page.locator("#kept-recipe")).to_be_visible()
    assert server.clip_path(batch["clip_ids"][1]).exists()
    page.locator("#discard-kept").click()
    rv.modal_button("Discard").click()
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Discarded. The print is a still again.")
    expect(page.locator("#kept-recipe")).to_have_count(0)
    expect(page.locator("#discard-kept")).to_have_count(0)
    assert not server.clip_path(batch["clip_ids"][1]).exists()
    assert server.original_path(pid).exists()
    rv.back_to_album()
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)
    expect(rv.print_(pid).locator("video")).to_have_count(0)


def test_discard_takes_in_the_drawer(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("that backpack")
    first, second, third = rv.make_takes(pid, 3)
    expect(rv.drawer).to_contain_text("three imaginings of the moment")

    # choose take 03, then discard take 01: asks first, and "Keep it around" changes nothing
    rv.takes.nth(2).click()
    rv.takes.nth(0).locator("[data-discard]").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Discard take 01?")
    expect(rv.modal).to_contain_text("It leaves the shoebox for good. The photo stays.")
    rv.modal_button("Keep it around").click()
    rv.wait_takes(3)
    assert server.clip_path(first).exists()

    rv.takes.nth(0).locator("[data-discard]").click()
    rv.modal_button("Discard").click()
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Discarded. The print is unchanged.")
    rv.wait_takes(2)
    expect(rv.drawer).to_contain_text("two imaginings of the moment")
    assert rv.take_ids() == [second, third]
    assert not server.clip_path(first).exists()
    assert rv.page.request.get(f"{server.url}/api/clips/{first}").status == 404
    # the chosen take is still the chosen one, now in second place
    expect(page.locator(".take.on video")).to_have_attribute("src", f"/media/clips/{third}.mp4")
    expect(page.locator("#keep")).to_have_text("Keep this imagining")

    # discarding the chosen take clears the choice
    rv.takes.nth(1).locator("[data-discard]").click()
    rv.modal_button("Discard").click()
    rv.wait_takes(1)
    expect(page.locator(".take.on")).to_have_count(0)
    expect(page.locator("#keep")).to_have_text("Choose a take first")
    assert rv.take_ids() == [second]

    # discarding the last one closes the drawer; the photo and its original stay
    rv.takes.nth(0).locator("[data-discard]").click()
    rv.modal_button("Discard").click()
    expect(rv.drawer).to_have_count(0)
    assert server.rows("SELECT COUNT(*) AS n FROM clips")[0]["n"] == 0
    assert server.original_path(pid).exists()
    rv.back_to_album()
    expect(rv.print_(pid)).to_be_visible()
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)


# ------------------------------------------------------------------ 4. recipes and regenerate


def test_details_show_the_recipe_of_a_take(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("portrait of gran", size=(48, 64))   # portrait: width and height swap
    rv.open(pid)
    page.locator("#scene").fill("she smooths her apron")
    page.locator('[data-occ="Holiday dinner"]').click()
    page.locator('[data-era="Disposable 2000s"]').click()
    page.locator('[data-seconds="3"]').click()
    page.locator('[data-size="small"]').click()
    page.locator('[data-takes="2"]').click()
    rv.imagine()
    rv.wait_takes(2)
    calls = server.calls()

    for i in (0, 1):
        rv.takes.nth(i).locator("[data-recipe]").click()
        rv.modal.wait_for()
        expect(rv.modal).to_contain_text(f"How take 0{i + 1} was made")
        expect(rv.modal).to_contain_text("The same prompt, seed and settings make it again.")
        expect(rv.drawer).to_have_count(0)        # the drawer steps aside for the recipe
        recipe = rv.recipe()
        assert list(recipe) == ["PROMPT", "NEGATIVE", "SEED", "ENGINE", "SETTINGS", "ERA", "OCCASION"]
        # exactly what the model received, not a paraphrase
        assert recipe["PROMPT"] == calls[i]["prompt"]
        assert recipe["PROMPT"].startswith(
            "she smooths her apron. steam rises off dishes, plates are passed. "
            "2000s disposable camera, hard flash, cool cast. ")
        assert recipe["NEGATIVE"] == calls[i]["negative_prompt"] == NEGATIVE
        assert recipe["SEED"] == str(calls[i]["seed"])
        assert recipe["ENGINE"] == "Sketch · Lightricks/LTX-Video"
        assert recipe["SETTINGS"] == "352×512 · 73 frames at 24 fps · 30 steps"
        assert recipe["ERA"] == ("Disposable 2000s\n"
                                 "eq=saturation=1.2:brightness=.08:contrast=1.15,noise=alls=6:allf=t")
        assert recipe["OCCASION"] == "Holiday dinner"
        rv.modal_button("Close").click()
        expect(rv.modal).to_have_count(0)
        rv.wait_takes(2)         # and comes back when the recipe is closed
    assert calls[0]["seed"] != calls[1]["seed"]
    assert len(server.calls()) == 2               # looking made nothing


def test_regenerate_with_the_exact_recipe(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("lake week")
    rv.open(pid)
    page.locator('[data-occ="Beach vacation"]').click()
    page.locator('[data-takes="2"]').click()
    page.locator("#scene").fill("everyone squints into the sun")
    old = rv.imagine()["clip_ids"]
    rv.wait_takes(2)
    source = server.calls()[1]

    rv.takes.nth(1).locator("[data-recipe]").click()
    rv.modal.wait_for()
    expect(rv.modal).to_contain_text("How take 02 was made")
    with page.expect_response(lambda r: r.url.endswith(f"/api/clips/{old[1]}/regenerate")) as info:
        rv.modal_button("Regenerate with this exact prompt").click()
    assert info.value.request.post_data_json == {}
    new = info.value.json()
    assert len(new["clip_ids"]) == 1 and new["clip_ids"][0] not in old

    # the drawer shows the new batch: one take, the regenerated one
    rv.wait_takes(1)
    expect(rv.dev).to_have_count(0)
    expect(rv.drawer).to_contain_text("one imagining of the moment")
    assert rv.take_ids() == new["clip_ids"]

    # the model got the same prompt, negative prompt, seed and settings as the source take
    calls = server.calls()
    assert len(calls) == 3
    again = calls[2]
    for key in ("prompt", "negative_prompt", "seed", "settings", "backend", "exact", "image_path"):
        assert again[key] == source[key], key
    assert [e["era"] for e in server.eras()] == ["90s camcorder"] * 3

    # and the new take's own recipe says the same
    rv.takes.nth(0).locator("[data-recipe]").click()
    recipe = rv.recipe()
    assert recipe["PROMPT"] == source["prompt"]
    assert recipe["SEED"] == str(source["seed"])
    assert recipe["OCCASION"] == "Beach vacation"
    rv.modal_button("Close").click()
    rv.wait_takes(1)


def test_tweak_prompt_regenerates_and_the_drawer_shows_the_new_batch(rv):
    """Regression for 499ece5: after Tweak prompt the old drawer must not sit under the
    developing overlay, and the drawer that opens afterwards holds the new batch."""
    page, server = rv.page, rv.server
    pid = rv.upload("the dunes")
    old = rv.make_takes(pid, 2, scene="grass bends in the wind")
    source = server.calls()[0]

    # Cancel and an emptied prompt both lead back to the same drawer, with nothing started
    rv.takes.nth(0).locator("[data-recipe]").click()
    rv.modal_button("Tweak prompt").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Tweak the prompt")
    expect(rv.modal.locator("#modal-input")).to_have_value(source["prompt"])
    expect(rv.modal.locator("#modal-input")).to_be_focused()
    rv.modal_button("Cancel").click()
    rv.wait_takes(2)
    rv.takes.nth(0).locator("[data-recipe]").click()
    rv.modal_button("Tweak prompt").click()
    rv.modal.locator("#modal-input").fill("   ")
    rv.modal_button("Imagine with this prompt").click()
    rv.wait_takes(2)
    assert rv.take_ids() == old
    assert len(server.calls()) == 2

    # the real tweak; "holdtake" keeps the new take developing while we look underneath
    tweaked = "A kite lifts over the dunes and the grass bends. holdtake"
    rv.takes.nth(0).locator("[data-recipe]").click()
    rv.modal_button("Tweak prompt").click()
    rv.modal.locator("#modal-input").fill(tweaked)
    with page.expect_response(lambda r: r.url.endswith(f"/api/clips/{old[0]}/regenerate")) as info:
        rv.modal_button("Imagine with this prompt").click()
    assert info.value.request.post_data_json == {"prompt": tweaked}
    new = info.value.json()

    rv.wait_developing()
    expect(rv.dev.locator(".dev-detail")).to_contain_text("TAKE 1 OF 1 · GENERATING 50%")
    expect(rv.modal).to_have_count(0)
    expect(rv.drawer).to_have_count(0)            # no stale drawer under the overlay
    expect(page.locator(".take")).to_have_count(0)

    server.release()
    rv.wait_takes(1)
    expect(rv.dev).to_have_count(0)
    expect(rv.drawer).to_contain_text("one imagining of the moment")
    assert rv.take_ids() == new["clip_ids"]
    assert not set(rv.take_ids()) & set(old)

    # the text went to the model as written, with the source take's seed and settings
    again = server.calls()[-1]
    assert again["prompt"] == tweaked and again["exact"] is True
    assert again["seed"] == source["seed"]
    assert again["settings"] == source["settings"]
    assert again["negative_prompt"] == source["negative_prompt"]
    rv.takes.nth(0).locator("[data-recipe]").click()
    rv.modal.wait_for()
    expect(rv.modal).to_contain_text("How take 01 was made")
    recipe = rv.recipe()
    assert recipe["PROMPT"] == tweaked
    assert recipe["SEED"] == str(source["seed"])
    assert recipe["ERA"].startswith("90s camcorder")
    rv.modal_button("Close").click()
    rv.wait_takes(1)


def test_how_this_was_made_for_a_kept_clip_and_regenerating_from_it(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("mom's mother, 1967")
    kept = rv.make_takes(pid, 1, scene="she turns toward the window")[0]
    source = server.calls()[0]
    rv.takes.nth(0).click()
    page.locator("#keep").click()
    expect(rv.print_(pid).locator(".badge.live")).to_be_visible()

    rv.open(pid)
    page.locator("#kept-recipe").click()
    rv.modal.wait_for()
    expect(rv.modal).to_contain_text("How the live imagining was made")
    recipe = rv.recipe()
    assert recipe["PROMPT"] == source["prompt"]
    assert recipe["NEGATIVE"] == NEGATIVE
    assert recipe["SEED"] == str(source["seed"])
    assert recipe["ENGINE"] == "Sketch · Lightricks/LTX-Video"
    assert recipe["SETTINGS"] == "704×480 · 121 frames at 24 fps · 30 steps"
    assert recipe["ERA"].startswith("90s camcorder\neq=saturation=1.1")
    assert recipe["OCCASION"] == "none"
    rv.modal_button("Close").click()
    expect(rv.modal).to_have_count(0)
    expect(rv.drawer).to_have_count(0)

    # regenerate from the kept clip: develops, then offers the new take; the kept one stays kept
    page.locator("#kept-recipe").click()
    with page.expect_response(lambda r: r.url.endswith(f"/api/clips/{kept}/regenerate")) as info:
        rv.modal_button("Regenerate with this exact prompt").click()
    new = info.value.json()["clip_ids"]
    rv.wait_takes(1)
    assert rv.take_ids() == new and new != [kept]
    again = server.calls()[-1]
    assert (again["prompt"], again["seed"], again["settings"]) == (source["prompt"], source["seed"], source["settings"])
    photo = rv.api("/api/photos")[0]
    assert photo["kept_clip"]["id"] == kept

    # keeping the new take replaces the live imagining on the print
    rv.takes.nth(0).click()
    page.locator("#keep").click()
    rv.toast.wait_for()
    expect(rv.toast).to_contain_text("Kept.")
    expect(rv.print_(pid).locator("video")).to_have_attribute("src", f"/media/clips/{new[0]}.mp4")
    assert rv.api("/api/photos")[0]["kept_clip"]["id"] == new[0]


# ------------------------------------------------------------------ 5. failures in plain words


def _last_batch_json(rv: Reverie) -> dict:
    return rv.api(urllib.request.urlparse(rv.batch_urls[-1]).path)


def _failed(server: Server) -> list[sqlite3.Row]:
    return server.rows("SELECT error, error_detail FROM clips WHERE status='failed' ORDER BY created_at, rowid")


def test_a_failed_take_shows_its_plain_sentence_not_the_exception(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("the year of the train set")
    rv.open(pid)
    page.locator("#scene").fill("the train goes round, failtake1")   # the fake's disk fills up
    rv.imagine()

    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("The take didn't develop.")
    # the page shows the stored sentence (clips.error); the raw exception stays in error_detail
    [row] = _failed(server)
    assert row["error"].startswith("The disk is full, so the take couldn't be saved.")
    assert row["error_detail"].startswith("OSError") and "No space left on device" in row["error_detail"]
    expect(rv.modal).to_contain_text(row["error"])
    expect(rv.dev).to_have_count(0)
    expect(rv.drawer).to_have_count(0)
    rv.assert_no_raw_exception_text()
    served = json.dumps(_last_batch_json(rv))
    assert row["error"] in served and "error_detail" not in served
    for needle in RAW_EXCEPTION_TEXT:
        assert needle not in served

    # Imagine again from the failure card makes a fresh attempt, which works this time
    rv.modal_button("Imagine again").click()
    rv.wait_takes(1)
    expect(rv.drawer.locator(".take-failed")).to_have_count(0)
    assert [c["nth"] for c in server.calls()] == [1, 2]
    rv.assert_no_raw_exception_text()
    rv.back_to_album()
    rv.assert_no_raw_exception_text()


def test_running_out_of_memory_at_every_setting_fails_in_plain_words(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("too much for the card")
    rv.open(pid)
    page.locator("#scene").fill("oomall")
    rv.imagine()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("The take didn't develop.")
    [row] = _failed(server)
    assert row["error"].startswith("Your graphics card ran out of memory making this take.")
    assert row["error_detail"] == "OutOfVRAM: out of memory while generating"
    expect(rv.modal).to_contain_text(row["error"])
    rv.assert_no_raw_exception_text()
    # one take, however many lighter attempts the app made for it before giving up
    calls = server.calls()
    assert {c["out_path"] for c in calls} == {calls[0]["out_path"]}
    weight = [c["settings"]["width"] * c["settings"]["height"] * c["settings"]["num_frames"] for c in calls]
    assert weight == sorted(weight, reverse=True)
    rv.modal_button("Close").click()
    rv.back_to_album()
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)
    rv.assert_no_raw_exception_text()


def test_a_take_made_lighter_after_running_out_of_memory_says_so(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("a long one")
    rv.open(pid)
    page.locator("#scene").fill("the kettle steams, oomlong")   # only fits as a 3-second clip
    expect(page.locator(".chip.on[data-seconds]")).to_have_text(["5 seconds"])
    batch = rv.imagine()
    rv.wait_takes(1)
    expect(rv.drawer.locator(".take-failed")).to_have_text(
        "The graphics card ran out of memory, so these takes were made shorter or smaller than asked. "
        "DETAILS shows what each one used.")
    rv.assert_no_raw_exception_text()
    first, second = server.calls()
    assert (first["settings"]["num_frames"], second["settings"]["num_frames"]) == (121, 73)
    assert (first["prompt"], first["seed"]) == (second["prompt"], second["seed"])

    rv.takes.nth(0).locator("[data-recipe]").click()
    rv.modal.wait_for()
    recipe = rv.recipe()
    assert recipe["SETTINGS"] == ("704×480 · 73 frames at 24 fps · 30 steps\n"
                                  "made lighter after the graphics card ran out of memory "
                                  "(asked for 704×480, 5 s)")
    assert recipe["SEED"] == str(first["seed"])

    # regenerating makes what the take really was: the lighter clip, with nothing to apologise for
    with page.expect_response(lambda r: r.url.endswith(f"/api/clips/{batch['clip_ids'][0]}/regenerate")):
        rv.modal_button("Regenerate with this exact prompt").click()
    rv.wait_takes(1)
    assert rv.take_ids() != batch["clip_ids"]
    expect(rv.drawer.locator(".take-failed")).to_have_count(0)
    assert [c["settings"]["num_frames"] for c in server.calls()] == [121, 73, 73]
    rv.takes.nth(0).locator("[data-recipe]").click()
    rv.modal.wait_for()
    assert rv.recipe()["SETTINGS"] == "704×480 · 73 frames at 24 fps · 30 steps"
    rv.modal_button("Close").click()


def test_when_every_take_fails_the_card_says_so_and_close_leaves_direct_usable(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("blurry one")
    rv.open(pid)
    page.locator('[data-takes="3"]').click()
    page.locator("#scene").fill("glitchall")
    rv.imagine()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("None of the takes developed.")
    rows = _failed(server)
    assert len(rows) == 3 and {r["error"] for r in rows} == {GENERIC_SENTENCE}
    assert rows[0]["error_detail"].startswith("ValueError: shape mismatch")
    expect(rv.modal).to_contain_text(GENERIC_SENTENCE)
    rv.assert_no_raw_exception_text()
    rv.modal_button("Close").click()
    expect(rv.modal).to_have_count(0)
    expect(rv.drawer).to_have_count(0)
    expect(page.locator("#scene")).to_have_value("glitchall")
    expect(page.locator("#imagine")).to_be_enabled()
    rv.back_to_album()
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)   # not stuck on DEVELOPING…
    rv.assert_no_raw_exception_text()


def test_a_partly_failed_batch_shows_the_good_takes_and_the_sentence(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("three tries")
    rv.open(pid)
    page.locator('[data-takes="3"]').click()
    page.locator("#scene").fill("a door swings, failtake1")
    batch = rv.imagine()
    rv.wait_takes(2)
    expect(rv.drawer).to_contain_text("two imaginings of the moment")
    [row] = _failed(server)
    assert row["error"].startswith("The disk is full")
    expect(rv.drawer.locator(".take-failed")).to_have_text(f"One take didn't develop. {row['error']}")
    assert rv.take_ids() == batch["clip_ids"][1:]
    rv.assert_no_raw_exception_text()

    # the good takes can still be kept
    rv.takes.nth(0).click()
    page.locator("#keep").click()
    rv.print_(pid).locator(".badge.live").wait_for()
    expect(rv.print_(pid).locator("video")).to_have_attribute("src", f"/media/clips/{batch['clip_ids'][1]}.mp4")


def test_unkept_takes_come_back_when_the_last_take_of_the_batch_failed(rv):
    page = rv.page
    pid = rv.upload("two tries")
    rv.open(pid)
    page.locator('[data-takes="2"]').click()
    page.locator("#scene").fill("a door swings, failtake2")
    batch = rv.imagine()
    rv.wait_takes(1)             # take 1 developed, take 2 failed
    expect(rv.drawer.locator(".take-failed")).to_contain_text("One take didn't develop.")
    rv.back_to_album()
    rv.open(pid)
    expect(rv.takes).to_have_count(1, timeout=QUICK_MS)
    assert rv.take_ids() == batch["clip_ids"][:1]


def test_restore_without_a_key_asks_first_then_fails_in_plain_words(rv):
    page = rv.page
    pid = rv.upload("for the keepers")
    rv.open(pid)
    page.locator('[data-engine="restore"]').click()
    expect(rv.preflight).to_have_text(NO_KEY_SENTENCE)
    page.locator("#scene").fill("he tips his cap")
    page.locator("#imagine").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("This may not work.", timeout=QUICK_MS)
    expect(rv.modal).to_contain_text(NO_KEY_SENTENCE)
    rv.modal_button("Try anyway").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("None of the takes developed.")
    expect(rv.modal).to_contain_text(NO_KEY_SENTENCE)
    rv.assert_no_raw_exception_text()


# ------------------------------------------------------------------ 6. remove, restore, purge


def test_removing_a_photo_sets_it_aside_and_keeps_the_original(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("five whole candles")
    keeper = rv.upload("stays in the tray", color=(30, 30, 30))
    clip = rv.make_takes(pid, 1)[0]
    original = server.original_path(pid)
    page.locator("#close-drawer").click()

    # step one asks; "Keep it" changes nothing
    page.locator("#remove-photo").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Remove this print?")
    expect(rv.modal).to_contain_text("Every imagining of it is discarded now. "
                                     "You'll be asked separately about the original photo.")
    rv.modal_button("Keep it").click()
    expect(page.locator(".direct-header")).to_contain_text("Direct this memory")
    assert len(rv.api("/api/photos")) == 2

    # Remove: the print leaves the tray, its takes go, and step two asks about the original
    page.locator("#remove-photo").click()
    rv.modal_button("Remove").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Delete the original too?")
    expect(rv.modal).to_contain_text("The original photo is still kept safe on this computer.")
    expect(rv.modal).to_contain_text("1 photo will be lost for good")
    expect(rv.modal_button("Delete 1 photo forever")).to_be_visible()
    expect(rv.prints).to_have_count(1)
    expect(rv.print_(pid)).to_have_count(0)
    expect(rv.print_(keeper)).to_be_visible()
    assert not server.clip_path(clip).exists()
    assert original.exists()

    rv.modal_button("Keep the original safe").click()
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Removed from the shoebox. The original photo is kept safe.")
    assert original.exists()
    assert rv.api("/api/originals/pending") == {"count": 1, "photos": [{"id": pid, "caption": "five whole candles"}]}

    # The page has no control for bringing a set-aside photo back; the API does it.
    assert page.request.post(f"{server.url}/api/photos/{pid}/restore").ok
    page.reload()
    expect(rv.prints).to_have_count(2)
    expect(rv.print_(pid).locator(".caption")).to_have_text("five whole candles")
    expect(rv.print_(pid).locator(".badge")).to_have_count(0)     # back as a still: takes were discarded
    assert rv.api("/api/originals/pending")["count"] == 0


def test_purging_originals_names_the_count_and_needs_it_confirmed(rv):
    page, server = rv.page, rv.server
    first = rv.upload("first to go", color=(200, 0, 0))
    second = rv.upload("second to go", color=(0, 200, 0))
    keeper = rv.upload("stays", color=(0, 0, 200))
    originals = {p: server.original_path(p) for p in (first, second, keeper)}

    # remove the first and keep its original safe (dismissing the card does the same as the button)
    rv.open(first)
    page.locator("#remove-photo").click()
    rv.modal_button("Remove").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Delete the original too?")
    page.locator(".modal-scrim").click(position={"x": 8, "y": 8})
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("Removed from the shoebox. The original photo is kept safe.")
    assert originals[first].exists()

    # removing the second: the confirmation counts every set-aside photo, this one included
    rv.open(second)
    page.locator("#remove-photo").click()
    rv.modal_button("Remove").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Delete the original too?")
    expect(rv.modal).to_contain_text("2 photos removed from the shoebox are still kept safe on this "
                                     "computer, including this one.")
    expect(rv.modal).to_contain_text("2 photos will be lost for good")
    expect(rv.modal).to_contain_text("There is no copy to bring back.")

    # the API refuses a purge whose confirm_count is not the number of photos lost
    wrong = page.request.post(f"{server.url}/api/originals/purge",
                              data={"photo_ids": [first, second], "confirm_count": 1})
    assert wrong.status == 409
    assert wrong.json()["detail"] == ("This deletes 2 original photos for good. "
                                      "Confirm with that number to go ahead.")
    not_removed = page.request.post(f"{server.url}/api/originals/purge",
                                    data={"photo_ids": [keeper], "confirm_count": 1})
    assert not_removed.status == 400
    assert all(p.exists() for p in originals.values())

    # the button carries the count, and sends it
    with page.expect_response(lambda r: r.url.endswith("/api/originals/purge")) as info:
        rv.modal_button("Delete 2 photos forever").click()
    assert info.value.status == 200
    sent = info.value.request.post_data_json
    assert sent["confirm_count"] == 2 and sorted(sent["photo_ids"]) == sorted([first, second])
    purged = info.value.json()
    assert (purged["ok"], purged["photos_lost"], purged["files_deleted"]) == (True, 2, 2)
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("2 photos deleted for good.")

    assert not originals[first].exists() and not originals[second].exists()
    assert originals[keeper].exists()
    assert rv.api("/api/originals/pending")["count"] == 0
    expect(rv.prints).to_have_count(1)
    expect(rv.print_(keeper)).to_be_visible()
    page.reload()
    expect(rv.prints).to_have_count(1)
