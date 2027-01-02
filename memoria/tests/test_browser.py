"""End-to-end browser tests: the real page against the real backend, generation faked.

Each test gets its own server (tests/browser_server.py, a subprocess on a free port with
a throwaway MEMORIA_DATA) and its own browser context in headless Google Chrome. Nothing
touches the real data folder, a GPU, or the network: the page has no reason to ask for
anything but the local server (its fonts are served from there too), and a request to
anywhere else is answered empty and fails the test.

The module skips when Playwright, Chrome or an ffmpeg binary is missing.

Two things are sped up, and nothing else about the page is changed:
- the page's poll intervals (2 s batch poll, 3 s reconnect poll) run twenty times faster;
- the fake model takes a fraction of a second per take.
A take whose prompt contains "holdtake" waits at "generating 50%" until the test calls
server.release(), which is how the developing state is observed without sleeping. The
other marker words are listed in tests/browser_server.py.

Every test fails on an unexpected console error, uncaught page error, request to another
host, Content-Security-Policy violation, or traceback in the server log (see the `launch`
fixture).

"""
import hashlib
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
FONT_FAMILIES = ("Young Serif", "Instrument Sans", "Space Mono", "Caveat")

# Tell the test about anything the page's Content-Security-Policy refuses, as it happens.
REPORT_CSP = """document.addEventListener("securitypolicyviolation", e => window.__reportCsp(
  JSON.stringify({directive: e.effectiveDirective, blocked: e.blockedURI, sample: e.sample, line: e.lineNumber})));"""

# Run the page's short polling intervals 20x faster. The 15 s album refresh is left alone.
FAST_POLLING = """(() => {
  const real = window.setInterval;
  window.setInterval = (fn, ms, ...rest) => real(fn, ms && ms <= 5000 ? Math.max(50, ms / 20) : ms, ...rest);
})();"""

MOTION_SUFFIX = "Home movie footage."
NEGATIVE = "worst quality, inconsistent motion, blurry, jittery, distorted"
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


def file_payload(name: str, data: bytes, mime: str | None = None) -> dict:
    """A file as Playwright's set_input_files takes it."""
    guess = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
    return {"name": name, "mimeType": mime or guess.get(name.rsplit(".", 1)[-1].lower(), "application/octet-stream"),
            "buffer": data}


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
            FAL_KEY="", AMBIENCE_BACKEND="none", VOICE_BACKEND="none", VIDEO_BACKEND="local", NUM_STEPS="30", NUM_FRAMES="121",
            LTX_MODEL="Lightricks/LTX-Video", FAL_MODEL="fal-ai/wan/v2.2-a14b/image-to-video",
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
        self.request_urls: list[str] = []       # every request the page made, in order
        self.request_failures: list[tuple[str, str]] = []
        self.csp_violations: list[dict] = []
        self.expected_csp: list[str] = []       # directives a test breaks on purpose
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

    def unexpected_csp_violations(self) -> list[dict]:
        return [v for v in self.csp_violations if v["directive"] not in self.expected_csp]

    def requests_elsewhere(self) -> list[str]:
        """Requests that were not for this server or for data the page already held."""
        return [u for u in self.request_urls
                if not u.startswith((self.server.url + "/", "data:", "blob:"))]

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

    def choose_files(self, files: list[tuple]):
        """Several at once: (name, bytes) or (name, bytes, mime) each."""
        self.page.set_input_files("#file-input", [file_payload(*f) for f in files])

    def watch_toasts(self):
        """Record every toast from now on (toast_texts), so passing ones can be checked."""
        self.page.evaluate("""() => { window.__toasts = [];
          new MutationObserver(() => { const t = document.querySelector('#toast')?.textContent;
            if (t && window.__toasts.at(-1) !== t) window.__toasts.push(t); })
            .observe(document.querySelector('#toasts'), {childList: true, subtree: true, characterData: true}); }""")

    def toast_texts(self) -> list[str]:
        return self.page.evaluate("window.__toasts")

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

    def api(self, path: str, body=None, method="POST"):
        """Ask the server directly: a GET, or `method` with a JSON body."""
        r = self.page.request.fetch(self.server.url + path, **({"method": method, "data": body} if body is not None else {}))
        assert r.ok, f"{method if body is not None else 'GET'} {path} -> {r.status}"
        return r.json()

    def add_quietly(self, caption: str, album: str | None = None) -> str:
        """A photo added without the page (reload to see it). Each caption gives its own picture."""
        color = tuple(hashlib.sha256(caption.encode()).digest()[:3])
        r = self.page.request.post(self.server.url + "/api/photos", params={"caption": caption, **({"album_id": album} if album else {})},
                                   multipart={"file": {"name": "p.jpg", "mimeType": "image/jpeg", "buffer": jpeg(color)}})
        assert r.ok, r.text()
        return r.json()["id"]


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
        context.expose_binding("__reportCsp", lambda source, v: rv.csp_violations.append(json.loads(v)))
        context.add_init_script(REPORT_CSP)

        def block(r):  # no network: anything not for the local server is answered empty
            rv.blocked.append(r.request.url)
            r.fulfill(status=200, content_type="text/css", body="")

        context.route(re.compile(rf"^(?!{re.escape(server.url)}/)"), block)
        rv.page.on("request", lambda r: rv.batch_urls.append(r.url) if "/api/batches/" in r.url else None)
        rv.page.on("request", lambda r: rv.request_urls.append(r.url))
        # Playwright only starts catching file choosers once something listens for them, and
        # switching that on takes a moment: listen from the start, so a chooser opened by a
        # key press right after expect_file_chooser() is never missed.
        rv.page.on("filechooser", lambda _chooser: None)
        rv.page.on("requestfailed", lambda r: rv.request_failures.append((r.url, r.failure or "")))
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
            strays = sorted(set(rv.blocked) | set(rv.requests_elsewhere()))
            if strays:
                problems.append(f"requests to other hosts: {strays}")
            if rv.unexpected_csp_violations():
                problems.append(f"Content-Security-Policy violations: {rv.unexpected_csp_violations()}")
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
    expect(page.locator(".tab")).to_have_text(["EVERYTHING", "+ ADD A PHOTO", "SORT BY DATE TAKEN",
                                               "BACK UP THE SHOEBOX"])
    expect(rv.prints).to_have_count(0)
    # the page asked this server for everything, its fonts included, and no one else for anything
    assert not rv.blocked and not rv.requests_elsewhere()
    assert server.url + "/fonts.css" in rv.request_urls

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
        "you have 7.5 GB free of 8.0 GB. Expect about 5 minutes in all, including loading the "
        "model, which happens only once. That is a guess until the first take is done.")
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
        "at a time); you have 7.5 GB free of 8.0 GB. Expect about 9 minutes in all, including "
        "loading the model, which happens only once. That is a guess until the first take is done.")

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
    expect(rv.dev.locator(".dev-detail")).to_contain_text(re.compile(r"TAKE 1 OF 2 · GENERATING 50% · ABOUT \d+ MINUTES — A GUESS UNTIL THE FIRST ONE IS DONE"))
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
            "Snow starts falling outside the window, holdtake. Gentle unwrapping motion, twinkling "
            "tree lights. Everything else in the photograph stays as it is. Small, natural movements. The camera is fixed on a tripod. "
            "Warm Kodachrome slide film look, deep grain. ")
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
    assert server.calls()[0]["prompt"].startswith(browser_server.SUGGESTION.rstrip(".") + ". Everything else in the photograph stays as it is. Small, natural movements. The camera is fixed on a tripod. "
                                                + "Faded 1980s print")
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
        'Person 1 looks up and waves. Person 1 says "Merry Christmas". The tree lights blink. ')


def test_renaming_a_person_keeps_what_was_typed_for_them(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("who is who")
    server.seed_faces(pid, [{"name": "Person 1", "l": 10, "t": 15, "w": 16, "h": 22},
                            {"name": "Person 2", "l": 50, "t": 15, "w": 16, "h": 22}])
    rv.open(pid)
    page.locator('.face[data-idx="1"]').click()
    page.locator("#action-1").fill("waves at the camera")
    page.locator('[data-rename="1"]').click()
    expect(rv.modal.locator(".modal-title")).to_have_text("Who is this?")
    rv.modal.locator("#modal-input").fill("Grandma Rose")
    rv.modal.locator("#modal-input").press("Enter")
    expect(page.locator('.face[data-idx="1"] .face-chip')).to_have_text("Grandma Rose")
    expect(page.locator(".person-card")).to_contain_text("What does Grandma Rose do next?")
    expect(page.locator("#action-1")).to_have_value("waves at the camera")
    expect(page.locator('[data-rename="1"]')).to_be_focused()
    rv.imagine()
    assert rv.last_animate_request["directions"] == [
        {"name": "Grandma Rose", "action": "waves at the camera", "line": ""}]
    rv.wait_takes(1)
    page.locator("#close-drawer").click()
    rv.back_to_album()
    rv.open(pid)
    expect(page.locator('.face[data-idx="1"] .face-chip')).to_have_text("Grandma Rose")


def test_what_was_typed_for_a_photo_is_still_there_later(rv):
    page, server = rv.page, rv.server
    one, two = rv.upload("the long letter"), rv.upload("the other one", color=(20, 90, 20))
    server.seed_faces(one, [{"name": "Person 1", "l": 10, "t": 15, "w": 16, "h": 22},
                            {"name": "Person 2", "l": 50, "t": 15, "w": 16, "h": 22}])
    rv.open(one)
    page.locator("#scene").fill("the porch swing creaks")
    page.locator('.face[data-idx="1"]').click()
    page.locator("#action-1").fill("folds the letter")
    page.locator("#line-1").fill("Well, I never.")
    page.locator('[data-occ="Beach vacation"]').click()
    page.locator('[data-era="Disposable 2000s"]').click()
    rv.back_to_album()

    rv.open(two)   # the other photo starts empty, in the era used last
    expect(page.locator("#scene")).to_have_value("")
    expect(page.locator(".person-card")).to_have_count(0)
    expect(page.locator(".chip.on[data-occ]")).to_have_count(0)
    expect(page.locator(".era-card.on")).to_contain_text("Disposable 2000s")
    page.locator('[data-era="Faded 80s print"]').click()

    def all_there():
        expect(page.locator("#scene")).to_have_value("the porch swing creaks")
        expect(page.locator("#action-1")).to_have_value("folds the letter")
        expect(page.locator("#line-1")).to_have_value("Well, I never.")
        expect(page.locator('.face[data-idx="1"]')).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".chip.on[data-occ]")).to_have_text(["Beach vacation"])
        expect(page.locator(".era-card.on")).to_contain_text("Disposable 2000s")
    rv.back_to_album()
    rv.open(one)
    all_there()
    rv.goto()      # a reload
    rv.open(one)
    all_there()

    # once it is used, the words stay for the next try, and so does the era, now the clip's
    rv.imagine()
    rv.wait_takes(1)
    assert rv.last_animate_request["directions"] == [
        {"name": "Person 2", "action": "folds the letter", "line": "Well, I never."}]
    draft = lambda: page.evaluate("id => JSON.parse(localStorage.getItem('reverie.drafts'))[id]", one)
    assert "era" not in draft() and "occasion" not in draft() and draft()["scene"] == "the porch swing creaks"
    page.locator("#close-drawer").click()

    # emptied boxes are forgotten, not kept as an empty draft
    page.locator("#scene").fill("")
    page.locator('[data-close-person="1"]').click()
    assert draft() is None
    rv.back_to_album()
    rv.open(one)
    expect(page.locator("#scene")).to_have_value("")
    expect(page.locator(".era-card.on")).to_contain_text("Disposable 2000s")


def test_a_photo_deleted_for_good_takes_its_words_along(rv):
    page = rv.page
    pid = rv.upload("say nothing")
    rv.open(pid)
    page.locator("#scene").fill("a secret")
    page.locator("#remove-photo").click()
    rv.modal_button("Remove").click()
    rv.modal_button("Delete 1 photo forever").click()
    expect(rv.toast).to_have_text("1 photo deleted for good.")
    assert "a secret" not in page.evaluate("localStorage.getItem('reverie.drafts') || ''")


def test_each_photo_reopens_in_its_own_clips_era(rv):
    page = rv.page
    slides, tape, still = rv.upload("slides"), rv.upload("tape", color=(20, 90, 20)), rv.upload("still", color=(9, 9, 90))
    for pid, era in ((slides, "Kodachrome 60s–70s"), (tape, "90s camcorder")):
        rv.open(pid)
        page.locator(f'[data-era="{era}"]').click()
        page.locator("#scene").fill("a breeze")
        rv.imagine()
        rv.wait_takes(1)
        rv.takes.first.click()
        page.locator("#keep").click()
        expect(rv.print_(pid).locator(".badge.live")).to_be_visible()
    rv.open(slides)
    expect(page.locator(".era-card.on")).to_contain_text("Kodachrome 60s–70s")
    expect(page.locator(".paper-foot span").first).to_have_text("KODACHROME 60S–70S")
    rv.back_to_album()
    rv.open(still)                      # no clip: the era that was on last
    expect(page.locator(".era-card.on")).to_contain_text("Kodachrome 60s–70s")
    rv.back_to_album()
    rv.open(tape)
    expect(page.locator(".era-card.on")).to_contain_text("90s camcorder")


def record_toasts(page):
    """Every toast from here on, in window.said, however quickly the next one replaces it."""
    page.evaluate("""() => { window.said = []; new MutationObserver(seen => {
        for (const m of seen) for (const n of m.addedNodes) if (n.id === 'toast') window.said.push(n.textContent);
      }).observe(document.querySelector('#toasts'), {childList: true}); }""")


def test_takes_that_finish_while_elsewhere_are_announced_once(rv):
    page, server = rv.page, rv.server
    candles, lake = rv.upload("five whole candles"), rv.upload("lake week", color=(20, 90, 20))
    record_toasts(page)
    rv.open(candles)
    page.locator("#scene").fill("she blows them out, holdtake")
    rv.imagine()
    rv.wait_developing()
    rv.dev.locator("#dev-close").click()
    rv.open(lake)                       # another print is open: nothing follows the first batch in front
    server.release()
    expect(rv.toast).to_have_text("The take of “five whole candles” is ready.")
    expect(rv.drawer).to_have_count(0)
    rv.back_to_album()
    expect(rv.print_(candles).locator(".badge")).to_have_count(0)
    page.wait_for_timeout(800)          # two more looks by the watcher
    assert page.evaluate("window.said") == ["The take of “five whole candles” is ready."]

    # in front of you: the drawer is the news, and there is no toast
    rv.open(lake)
    page.locator("#scene").fill("ripples")
    rv.imagine()
    rv.wait_takes(1)
    page.wait_for_timeout(800)
    assert page.evaluate("window.said.length") == 1


def test_two_batches_in_the_making_are_each_announced(rv):
    page, server = rv.page, rv.server
    first, second = rv.upload("good luck"), rv.upload("bad luck", color=(20, 90, 20))
    record_toasts(page)
    for pid, scene in ((first, "holdtake"), (second, "failtake1")):   # the second waits its turn
        rv.open(pid)
        page.locator("#scene").fill(scene)
        rv.imagine()
        rv.dev.locator("#dev-close").click()
    server.release()
    page.wait_for_function("() => window.said.length === 2")
    ready, failed = sorted(page.evaluate("window.said"), key=lambda t: "bad luck" in t)
    assert ready == "The take of “good luck” is ready."
    assert failed.startswith("The take of “bad luck” didn't develop. ") and "disk" in failed
    expect(rv.modal).to_have_count(0)


def test_a_hidden_tab_says_ready_in_its_title(rv):
    page, server = rv.page, rv.server
    hide = """on => { Object.defineProperty(document, 'hidden', {configurable: true, get: () => on});
                      document.dispatchEvent(new Event('visibilitychange')); }"""
    pid = rv.upload("gone for tea")
    rv.open(pid)
    page.locator("#scene").fill("steam, holdtake")
    rv.imagine()
    rv.wait_developing()
    rv.dev.locator("#dev-close").click()
    page.evaluate(hide, True)
    server.release()
    expect(page).to_have_title("● Ready · Reverie — the shoebox from the attic")
    expect(rv.toast).to_have_count(0)
    page.evaluate(hide, False)
    expect(page).to_have_title("Reverie — the shoebox from the attic")
    expect(rv.toast).to_have_text("The take of “gone for tea” is ready.")


def test_a_silent_kept_clip_can_be_watched_full_size(rv):
    page = rv.page
    pid, clip = keep_a_take(rv, "no sound at all")
    rv.open(pid)
    framed = page.locator(".direct-photo").bounding_box()
    watch = page.locator("#watch-kept")
    expect(watch).to_have_text("WATCH FULL SIZE")
    watch.click()
    video = rv.modal.locator("video")
    expect(video).to_have_attribute("src", re.compile(rf"^/media/clips/{clip}\.mp4"))
    assert video.evaluate("v => [v.muted, v.loop, v.controls, getComputedStyle(v).objectFit]") == [True, True, True, "contain"]
    box = video.bounding_box()
    assert box["width"] > framed["width"] and box["y"] >= 0
    close = rv.modal_button("Close").bounding_box()
    assert close["y"] + close["height"] <= 900           # nothing is pushed off a 900 px window
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    expect(watch).to_be_focused()


def test_finding_a_print_by_its_caption(rv):
    page = rv.page
    for i in range(11):
        rv.add_quietly(f"print number {i}")
    rv.goto()
    expect(page.locator("#find")).to_have_count(0)                  # a small shoebox needs no search
    kitchen, summer = rv.add_quietly("Grandma's kitchen, Été 1984"), rv.add_quietly("summer kitchen")
    rv.goto()
    expect(rv.prints).to_have_count(13)
    find = page.locator("#find")
    find.press_sequentially("KITCHEN ete")
    expect(find).to_have_value("KITCHEN ete")                       # nothing was redrawn under the typing
    expect(find).to_be_focused()
    expect(rv.print_(kitchen)).to_be_visible()
    expect(rv.print_(summer)).to_be_hidden()
    expect(page.locator("#found")).to_have_text("1 FOUND")
    assert page.locator(".print:visible").count() == 1

    rv.open(kitchen)                                                # it is still there on the way back
    rv.back_to_album()
    expect(find).to_have_value("KITCHEN ete")
    assert page.locator(".print:visible").count() == 1

    find.fill("volcano")
    expect(page.locator("#found")).to_have_text("NO CAPTION HERE HAS THAT")
    find.press("Escape")
    expect(find).to_have_value("")
    expect(page.locator("#found")).to_have_text("")
    assert page.locator(".print:visible").count() == 13
    find.fill("summer")
    page.locator("#clear-find").click()
    expect(find).to_be_focused()
    expect(page.locator("#clear-find")).to_be_hidden()
    assert page.locator(".print:visible").count() == 13
    assert not [u for u in rv.request_urls if "kitchen" in u.lower()]


def test_the_search_stays_inside_the_open_album_and_says_what_it_leaves_out(rv):
    page = rv.page
    album = rv.api("/api/albums", {"name": "Summers"})["id"]
    for i in range(12):
        rv.add_quietly(f"print number {i}", album if i < 2 else None)
    rv.add_quietly("the lake house")
    rv.goto()
    page.locator(f'[data-tab="album:{album}"]').click()
    expect(rv.prints).to_have_count(2)
    page.locator("#find").fill("lake")
    expect(page.locator("#found")).to_have_text("NO CAPTION HERE HAS THAT · 1 IN EVERYTHING")
    page.locator('[data-tab="EVERYTHING"]').click()
    expect(page.locator("#found")).to_have_text("1 FOUND")


def test_putting_several_prints_in_an_album_at_once(rv):
    page = rv.page
    old = rv.api("/api/albums", {"name": "Attic"})["id"]
    a, b, c, d = (rv.add_quietly(name, old if i < 2 else None) for i, name in enumerate(("one", "two", "three", "four")))
    rv.goto()
    page.locator("#choose").click()
    expect(page.locator("#chosen-count")).to_have_text("Tap the prints you want")
    expect(page.locator("#choose-album")).to_be_disabled()
    rv.print_(a).click()
    expect(rv.print_(a)).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".direct-header")).to_have_count(0)         # marked, not opened
    page.locator(f'[data-tab="album:{old}"]').click()               # marks outlive a change of tab
    rv.print_(b).click()
    page.locator('[data-tab="EVERYTHING"]').click()
    rv.print_(c).focus()
    page.keyboard.press("Enter")                                    # and work from the keyboard
    expect(page.locator("#chosen-count")).to_have_text("3 photos chosen")

    page.locator("#choose-album").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("Which album do these 3 prints belong in?")
    rv.modal.locator("#modal-input").fill("Summers")
    rv.modal.locator("#modal-input").press("Enter")
    expect(rv.toast).to_have_text("3 photos put in Summers.")
    expect(page.locator(".choose-bar")).to_have_count(0)
    expect(page.locator("#choose")).to_be_focused()
    new = next(x for x in rv.api("/api/albums") if x["name"] == "Summers")
    assert new["count"] == 3
    page.locator(f'[data-tab="album:{new["id"]}"]').click()
    expect(rv.prints).to_have_count(3)

    # everything shown, nothing, and Escape leaves without moving anything
    page.locator('[data-tab="EVERYTHING"]').click()
    page.locator("#choose").click()
    page.locator("#choose-all").click()
    expect(page.locator("#chosen-count")).to_have_text("4 photos chosen")
    expect(page.locator("#choose-all")).to_have_text("None of these")
    page.locator("#choose-all").click()
    expect(page.locator("#chosen-count")).to_have_text("Tap the prints you want")
    page.keyboard.press("Escape")
    expect(page.locator(".choose-bar")).to_have_count(0)
    rv.open(d)                                                      # a tap opens a print again


def test_a_film_of_an_album_is_saved(rv):
    page = rv.page
    album = rv.api("/api/albums", {"name": "Christmas, all of it"})["id"]
    shots = [keep_a_take(rv, "tree")[0], keep_a_take(rv, "dinner", color=(20, 90, 20))[0]]
    rv.api("/api/photos/album", {"photo_ids": shots[:1], "album_id": album}, method="PUT")
    rv.goto()
    page.locator(f'[data-tab="album:{album}"]').click()
    expect(page.locator("#make-film")).to_have_count(0)             # one clip is no film
    rv.api("/api/photos/album", {"photo_ids": shots, "album_id": album}, method="PUT")
    rv.goto()
    page.locator(f'[data-tab="album:{album}"]').click()
    page.locator("#make-film").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("Make a film of Christmas, all of it?")
    expect(rv.modal_button("Not now")).to_be_focused()
    with page.expect_download() as info:
        rv.modal_button("Make the film").click()
    assert info.value.suggested_filename == "Christmas, all of it.mp4"
    said = what_ffmpeg_says(info.value.path())
    assert "Video: h264" in said and "AI-generated" in said
    expect(rv.toast).to_have_text("The film is ready. Every part says it was imagined from a photograph.")


def test_a_backup_that_cannot_fit_says_so_instead_of_starting(rv):
    page = rv.page
    rv.upload("keep me safe")
    message = "There isn't room to pack a backup: it needs about 2.1 GB, and 300.0 MB is free on this computer. Free some space, then try again."
    page.route("**/api/backup/space", lambda route: route.fulfill(json={"ok": False, "needed": 1, "free": 0, "message": message}))
    page.get_by_role("button", name="BACK UP THE SHOEBOX").click()
    expect(rv.toast).to_have_text(message)
    assert not [u for u in rv.request_urls if u.endswith("/api/backup")]


def test_what_people_say_is_subtitled(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("christmas morning")
    server.seed_faces(pid, [{"name": "Mom", "l": 10, "t": 15, "w": 16, "h": 22},
                            {"name": "Danny, 7", "l": 42, "t": 20, "w": 16, "h": 22}])
    rv.open(pid)
    for i, line in enumerate(["Merry <b>Christmas</b>", "Is it for me?"]):
        page.locator(".face").nth(i).click()
        page.locator(".person-card").nth(i).locator('[data-dir-field="line"]').fill(line)
    rv.imagine()
    rv.wait_takes(1)

    # over the take, in step with the picture: one line, then the other, then round again
    line = rv.takes.locator(".subtitle span")
    seek = "(v, t) => { v.pause(); v.currentTime = t * v.duration; }"
    video = rv.takes.locator("video")
    expect(line).to_be_visible()
    expect(line).to_have_text("Merry <b>Christmas</b>")   # what was typed, as text
    page.wait_for_function("() => document.querySelector('.take video').duration > 0")
    video.evaluate(seek, 0.75)
    expect(line).to_have_text("Is it for me?")
    video.evaluate(seek, 0.1)
    expect(line).to_have_text("Merry <b>Christmas</b>")

    page.locator("[data-recipe]").click()
    assert rv.recipe()["SUBTITLE"] == "Merry <b>Christmas</b>\nIs it for me?"
    rv.modal_button("Close").click()

    # on the print, only while the clip plays
    page.locator(".take-choose").click()
    page.locator("#keep").click()
    printed = rv.print_(pid).locator(".subtitle")
    expect(printed).to_have_count(1)
    page.mouse.move(2, 2)
    page.evaluate("document.activeElement.blur()")
    expect(printed).to_be_hidden()
    rv.print_(pid).hover()
    expect(printed).to_be_visible()


def test_a_take_with_nobody_speaking_has_no_subtitle(rv):
    rv.make_takes(rv.upload("a quiet one"))
    expect(rv.page.locator(".subtitle")).to_have_count(0)
    rv.page.locator("[data-recipe]").click()
    assert "SUBTITLE" not in rv.recipe()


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
    expect(rv.preflight).to_contain_text("Expect about 5 minutes in all, including loading the model")
    expect(rv.preflight).not_to_have_class(re.compile(r"\bwarn\b"))
    page.locator('[data-seconds="5"]').click()
    page.locator('[data-size="small"]').click()
    expect(rv.preflight).to_contain_text("needs about 5.6 GB")
    expect(rv.preflight).not_to_have_class(re.compile(r"\bwarn\b"))
    page.locator('[data-takes="3"]').click()
    expect(rv.preflight).to_contain_text("3 takes at these settings need about 5.6 GB of graphics memory each")
    expect(rv.preflight).to_contain_text("Expect about 13 minutes in all, including loading the model, "
                                         "which happens only once. That is a guess until the first take is done.")


def test_preflight_line_without_a_gpu_and_for_restore_without_a_key(launch):
    rv = launch(gpu="none")
    page = rv.page
    rv.open(rv.upload("no card here"))
    expect(rv.preflight).to_have_class(re.compile(r"\bwarn\b"))
    expect(rv.preflight).to_have_text("Sketch needs an NVIDIA graphics card and none was found. "
                                      "Choose Restore to make it in the cloud instead.")
    page.locator('[data-engine="restore"]').click()
    expect(page.locator(".engine-card.on")).to_contain_text("Restore")
    # it says, before the button, that the photo leaves this computer and where it goes
    expect(page.locator(".engine-card.on")).to_contain_text("sent to fal.ai, a cloud service")
    expect(page.locator("#cloud-notice")).to_contain_text("This sends a copy of the photo to fal.ai")
    expect(page.locator("#imagine")).to_have_attribute("aria-describedby", "cloud-notice")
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
    assert [(c["backend"], c["settings"]["model"]) for c in server.calls()[1:]] == [("fal", "fal-ai/wan/v2.2-a14b/image-to-video")] * 2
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
    page.locator('.tab[data-tab="occ:BIRTHDAY"]').click()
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
            "She smooths her apron. Steam rises off dishes, plates are passed. "
            "Everything else in the photograph stays as it is. Small, natural movements. The camera is fixed on a tripod. "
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
    expect(rv.modal).not_to_contain_text("other photo")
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
    waiting = rv.api("/api/originals/pending")
    assert waiting["count"] == 1 and waiting["photos"][0]["id"] == pid and waiting["photos"][0]["live"] is False

    # the door to Set aside, and the way back
    expect(page.locator("#aside-door")).to_have_text("1 photo set aside · its original is kept safe")
    page.locator("#aside-door").click()
    expect(page.locator("h1")).to_have_text("Set aside")
    card = page.locator(f'[data-aside="{pid}"]')
    expect(card.locator(".caption")).to_have_text("five whole candles")
    expect(card.locator(".aside-meta")).to_have_text(re.compile(r"^SET ASIDE \d+ \w+ · ORIGINAL KEPT SAFE$"))
    card.get_by_role("button", name="Bring back five whole candles").click()
    expect(rv.toast).to_have_text("Back in the shoebox as a still.")
    expect(page.locator(".empty")).to_have_text("Nothing is set aside.")
    page.locator("#aside-back").click()
    expect(page.locator("#aside-door")).to_have_count(0)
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

    # removing the second: the question is about this photo only, and says the other is safe
    rv.open(second)
    page.locator("#remove-photo").click()
    rv.modal_button("Remove").click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Delete the original too?")
    expect(rv.modal).to_contain_text("The original photo is still kept safe on this computer.")
    expect(rv.modal).to_contain_text("1 photo will be lost for good")
    expect(rv.modal).to_contain_text("There is no copy to bring back.")
    expect(rv.modal).to_contain_text("The other photo you set aside earlier is not touched.")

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

    # the button carries the count, and sends this photo alone
    with page.expect_response(lambda r: r.url.endswith("/api/originals/purge")) as info:
        rv.modal_button("Delete 1 photo forever").click()
    assert info.value.status == 200
    assert info.value.request.post_data_json == {"photo_ids": [second], "confirm_count": 1}
    purged = info.value.json()
    assert (purged["ok"], purged["photos_lost"], purged["files_deleted"]) == (True, 1, 1)
    rv.toast.wait_for()
    expect(rv.toast).to_have_text("1 photo deleted for good.")

    assert not originals[second].exists()
    assert originals[first].exists() and originals[keeper].exists()
    assert [p["id"] for p in rv.api("/api/originals/pending")["photos"]] == [first]
    expect(rv.prints).to_have_count(1)
    expect(rv.print_(keeper)).to_be_visible()
    assert page.request.post(f"{server.url}/api/photos/{first}/restore").ok
    page.reload()
    expect(rv.prints).to_have_count(2)


def test_a_removed_photo_comes_back_live_with_the_imagining_that_was_kept(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("the good one")
    first, second = rv.make_takes(pid, 2)
    page.locator(f'[data-k="take:{second}"]').click()
    page.locator("#keep").click()
    expect(rv.print_(pid).locator(".badge.live")).to_be_visible()

    rv.open(pid)
    page.locator("#remove-photo").click()
    expect(rv.modal).to_contain_text("The imagining you kept stays with the photo until you delete it for good.")
    rv.modal_button("Remove").click()
    expect(rv.modal).to_contain_text("kept safe on this computer, with the imagining you kept.")
    expect(rv.modal).to_contain_text("The imagining goes with it.")
    rv.modal_button("Keep the original safe").click()
    assert server.clip_path(second).exists() and not server.clip_path(first).exists()

    page.locator("#aside-door").click()
    expect(page.locator(".aside-meta")).to_contain_text("WITH ITS IMAGINING")
    page.locator(f'[data-bring="{pid}"]').click()
    expect(rv.toast).to_have_text("Back in the shoebox, live again.")
    page.locator("#aside-back").click()
    expect(rv.print_(pid).locator(".badge.live")).to_be_visible()
    expect(rv.print_(pid).locator("video")).to_have_attribute("src", f"/media/clips/{second}.mp4")


def test_set_aside_deletes_one_or_all_for_good_only_when_confirmed(rv):
    page, server = rv.page, rv.server
    ids = [rv.upload(f"photo {i}", color=(40 * i, 90, 120)) for i in range(1, 5)]
    paths = {i: server.original_path(i) for i in ids}
    for i in ids[:3]:
        assert page.request.delete(f"{server.url}/api/photos/{i}").ok
    page.reload()
    page.locator("#aside-door").click()
    expect(page.locator(".aside-card")).to_have_count(3)

    # one photo: the safe choice has the focus, and only that photo goes
    page.locator(f'[data-lose="{ids[1]}"]').click()
    expect(rv.modal).to_contain_text("photo 2")
    expect(rv.modal).not_to_contain_text("photo 1")
    expect(rv.modal_button("Keep it safe")).to_be_focused()
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    assert all(p.exists() for p in paths.values())
    page.locator(f'[data-lose="{ids[1]}"]').click()
    rv.modal_button("Delete 1 photo forever").click()
    expect(rv.toast).to_have_text("1 photo deleted for good.")
    expect(page.locator(".aside-card")).to_have_count(2)
    assert not paths[ids[1]].exists() and all(paths[i].exists() for i in ids if i != ids[1])

    # several: the number has to be typed
    page.locator("#lose-all").click()
    expect(rv.modal_button("Type 2 first")).to_be_disabled()
    rv.modal.locator("#modal-input").fill("3")
    rv.modal.locator("#modal-input").press("Enter")
    expect(rv.modal_button("Type 2 first")).to_be_disabled()
    assert paths[ids[0]].exists() and paths[ids[2]].exists()
    rv.modal.locator("#modal-input").fill("2")
    with page.expect_response(lambda r: r.url.endswith("/api/originals/purge")) as info:
        rv.modal_button("Delete 2 photos forever").click()
    sent = info.value.request.post_data_json
    assert sent == {"photo_ids": [ids[0], ids[2]], "confirm_count": 2}
    expect(rv.toast).to_have_text("2 photos deleted for good.")
    expect(page.locator(".empty")).to_have_text("Nothing is set aside.")
    expect(page.locator("#aside-back")).to_be_focused()
    assert [i for i in ids if paths[i].exists()] == [ids[3]]


def test_clearing_the_takes_nobody_kept(rv):
    page, server = rv.page, rv.server
    undecided = rv.upload("not chosen yet", color=(20, 90, 20))
    d = rv.make_takes(undecided, 1, scene="a dog wanders past")[0]
    page.locator("#close-drawer").click()
    rv.back_to_album()
    chosen = rv.upload("has a kept one")
    a, b, c = rv.make_takes(chosen, 3)
    page.locator(f'[data-k="take:{b}"]').click()
    page.locator("#keep").click()

    line = page.locator("#unkept")
    expect(line).to_contain_text("3 takes you didn't keep · ")
    line.click()
    expect(rv.modal).to_contain_text("1 of them is on prints where you haven't chosen one yet.")
    expect(rv.modal_button("Leave them")).to_be_focused()
    page.keyboard.press("Escape")
    assert all(server.clip_path(x).exists() for x in (a, b, c, d))

    line.click()
    rv.modal.get_by_role("button", name=re.compile(r"^Clear 2 takes beside a kept one")).click()
    expect(rv.toast).to_contain_text("Cleared 2 takes. That freed ")
    assert [server.clip_path(x).exists() for x in (a, b, c, d)] == [False, True, False, True]
    expect(page.locator("#unkept")).to_contain_text("1 take you didn't keep")
    expect(rv.print_(chosen).locator(".badge.live")).to_be_visible()

    page.locator("#unkept").click()
    rv.modal.get_by_role("button", name=re.compile(r"^Clear 1 take \(")).click()
    expect(rv.toast).to_contain_text("Cleared 1 take.")
    expect(page.locator("#unkept")).to_have_count(0)
    assert server.clip_path(b).exists() and not server.clip_path(d).exists()


def test_the_other_takes_can_be_reached_after_keeping_one(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("second thoughts")
    a, b, c = rv.make_takes(pid, 3)
    page.locator(f'[data-k="take:{b}"]').click()
    page.locator("#keep").click()
    expect(rv.print_(pid).locator(".badge.live")).to_be_visible()

    rv.open(pid)
    expect(rv.drawer).to_have_count(0)                         # a kept print opens without the drawer, as before
    expect(page.locator("#all-takes")).to_have_text("SEE THE OTHER TAKES")
    page.locator("#all-takes").click()
    rv.wait_takes(3)
    assert rv.take_ids() == [b, c, a]                          # the kept one, then newest first
    expect(rv.takes.nth(0).locator(".take-pick")).to_have_text("✓ the one on the print")
    expect(rv.takes.nth(0).locator("[data-discard]")).to_have_count(0)
    expect(page.locator("#keep")).to_have_text("This one is on the print")
    page.locator("#keep").click()                              # does nothing
    expect(rv.takes).to_have_count(3)

    page.locator(f'[data-k="take:{a}"]').click()
    expect(page.locator("#keep")).to_have_text("Keep this one instead")
    page.locator("#keep").click()
    expect(rv.print_(pid).locator("video")).to_have_attribute("src", f"/media/clips/{a}.mp4")
    assert server.rows("SELECT id FROM clips WHERE kept=1")[0]["id"] == a
    assert all(server.clip_path(x).exists() for x in (a, b, c))


def test_changing_the_look_of_a_kept_clip(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("another decade")
    cid = rv.make_takes(pid, 1)[0]
    page.locator(f'[data-k="take:{cid}"]').click()
    page.locator("#keep").click()
    before = rv.print_(pid).locator("video").get_attribute("src")
    made = len(server.calls())

    rv.open(pid)
    page.locator("#change-look").click()
    expect(rv.modal.locator(".chip.on")).to_have_text("90s camcorder")
    rv.modal_button("Faded 80s print").click()
    expect(rv.toast).to_have_text("The look is Faded 80s print now.", timeout=20000)
    assert server.rows("SELECT era FROM clips WHERE id=?", (cid,))[0]["era"] == "Faded 80s print"
    assert len(server.calls()) == made                         # nothing was made again
    page.locator("#kept-recipe").click()
    assert "made as 90s camcorder, and changed since" in rv.recipe()["ERA"]
    rv.modal_button("Close").click()

    page.locator("#change-look").click()
    rv.modal_button("No look").click()
    expect(rv.toast).to_have_text("The look is off. This is the plain picture.", timeout=20000)
    rv.back_to_album()
    after = rv.print_(pid).locator("video").get_attribute("src")
    assert after != before and after.startswith(f"/media/clips/{cid}.mp4?v=")


def test_the_direct_screen_counts_this_months_restore_takes(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("for the keepers")
    conn = sqlite3.connect(server.data / "memoria.db", timeout=5)
    with conn:
        conn.executemany("INSERT INTO cloud_takes VALUES (?, 'wan', ?, ?)",
                         [("a", time.time(), 1), ("b", time.time(), 0), ("old", 1.0, 1)])
    conn.close()
    rv.open(pid)
    expect(page.locator("#cloud-month")).to_have_count(0)      # Sketch costs nothing
    page.locator('[data-engine="restore"]').click()
    expect(page.locator("#cloud-month")).to_have_text(re.compile(
        r"^[A-Z]+ SO FAR: 2 RESTORE TAKES SENT, 1 NOT FINISHED · FAL.AI'S BILL HAS THE AMOUNT$"))


# ------------------------------------------------------------------ 7. thumbnails in the album


def png(color=(90, 120, 180), size=(64, 48)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_album_shows_thumbnails_and_every_other_screen_the_original(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("lake week", size=(1600, 1200))
    photo = rv.api("/api/photos")[0]
    assert photo["thumb"].startswith("/media/thumbs/") and photo["url"].startswith("/media/originals/")
    assert (photo["width"], photo["height"]) == (1600, 1200)

    # the print loads the small copy, lazily, with the photo's own size to hold the layout
    img = rv.print_(pid).locator(".frame img")
    expect(img).to_have_attribute("src", photo["thumb"])
    expect(img).to_have_attribute("loading", "lazy")
    expect(img).to_have_attribute("decoding", "async")
    expect(img).to_have_attribute("width", "1600")
    expect(img).to_have_attribute("height", "1200")
    page.wait_for_function("i => i.complete && i.naturalWidth === 640 && i.naturalHeight === 480", arg=img.element_handle())
    assert server.url + photo["url"] not in rv.request_urls, "the album fetched the full original"
    # the size attributes change nothing on screen: the picture still fills its frame exactly
    assert page.evaluate("""id => { const f = document.querySelector(`[data-print="${id}"] .frame`);
        const a = f.getBoundingClientRect(), b = f.querySelector('img').getBoundingClientRect();
        return [a.x, a.y, a.width, a.height].every((v, i) => Math.abs(v - [b.x, b.y, b.width, b.height][i]) < 0.01)
          && getComputedStyle(f.querySelector('img')).objectFit === 'cover'; }""", pid)

    # Direct, the developing print and the picture under each take are the original
    rv.open(pid)
    direct = page.locator(".direct-photo img")
    expect(direct).to_have_attribute("src", photo["url"])
    page.wait_for_function("i => i.complete && i.naturalWidth === 1600", arg=direct.element_handle())
    page.locator("#scene").fill("the water glitters holdtake")
    rv.imagine()
    rv.wait_developing()
    expect(page.locator("#dev .dev-photo img")).to_have_attribute("src", photo["url"])
    server.release()
    rv.wait_takes(1)
    expect(rv.takes.locator(".take-frame img")).to_have_attribute("src", photo["url"])


def test_a_missing_thumbnail_falls_back_to_the_photo_itself(rv):
    page = rv.page
    pid = rv.upload("lake week", size=(800, 600))
    photo = rv.api("/api/photos")[0]
    rv.allow_console(r"status of 404 .*/media/thumbs/")
    page.route("**/media/thumbs/**", lambda r: r.fulfill(status=404, body=""))
    page.reload()
    img = rv.print_(pid).locator(".frame img")
    expect(img).to_have_attribute("src", photo["url"])
    page.wait_for_function("i => i.complete && i.naturalWidth === 800", arg=img.element_handle())


NO_FFMPEG_AHEAD = ("The era's look is added by ffmpeg, which isn't on this computer, so the takes "
                   "will come without it. Install ffmpeg to have the look.")
NO_FFMPEG_AFTER = ("The era's look is added by ffmpeg, which isn't on this computer, so the take was "
                   "kept as it came. Install ffmpeg, then make the take again.")


def test_an_era_look_that_cant_be_added_is_warned_of_before_and_after(rv):
    page, server = rv.page, rv.server
    (server.control / "noffmpeg").touch()
    pid = rv.upload("the porch")
    rv.open(pid)
    pre = page.locator("#preflight")
    expect(pre).to_contain_text(NO_FFMPEG_AHEAD)
    expect(pre).to_have_class(re.compile(r"\bwarn\b"))
    expect(page.locator("#imagine")).to_be_enabled()  # a warning, not a stop: the takes still develop
    page.locator('[data-takes="2"]').click()
    expect(pre).to_contain_text(NO_FFMPEG_AHEAD)
    rv.imagine()
    rv.wait_takes(2)
    banner = rv.page.locator(".drawer .take-failed", has_text="look couldn't be added")
    expect(banner).to_have_text("The 90s camcorder look couldn't be added to these takes. " + NO_FFMPEG_AFTER)
    expect(banner).to_have_attribute("role", "status")
    rv.page.locator('[data-recipe="0"]').click()
    expect(rv.modal).to_contain_text(NO_FFMPEG_AFTER)
    page.keyboard.press("Escape")
    # with ffmpeg back, nothing is said
    (server.control / "noffmpeg").unlink()
    rv.page.locator("#reroll").click()
    rv.page.locator(".drawer").wait_for()
    expect(rv.takes).to_have_count(2)
    expect(rv.page.locator(".drawer .take-failed", has_text="look couldn't be added")).to_have_count(0)
    expect(pre).not_to_contain_text("ffmpeg")


def test_a_photo_with_a_view_copy_is_shown_from_it_and_the_picker_takes_heic(rv):
    """A HEIC original can't be shown by Chrome, so the page uses the API's `view` for it."""
    page = rv.page
    pid = rv.upload("from the phone")
    real = rv.api("/api/photos")
    view = real[0]["thumb"]  # stands in for a HEIC's JPEG view copy
    answer = [{**p, "url": p["url"].rsplit(".", 1)[0] + ".heic", "view": view} for p in real]
    page.route(re.compile(r"/api/photos$"), lambda r: r.fulfill(json=answer))
    page.reload()
    rv.open(pid)
    expect(page.locator(".direct-photo img")).to_have_attribute("src", view)
    accept = page.locator("#file-input").get_attribute("accept").split(",")
    assert {"image/heic", "image/heif", ".heic", ".heif"} <= set(accept)


def test_a_photo_list_without_thumbnails_still_shows_the_album(rv):
    """An older server answer (no thumb, no size) must not break the print."""
    page = rv.page
    pid = rv.upload("lake week")
    old = [{k: v for k, v in p.items() if k not in ("thumb", "width", "height")} for p in rv.api("/api/photos")]
    page.route(re.compile(r"/api/photos$"), lambda r: r.fulfill(json=old))
    page.reload()
    img = rv.print_(pid).locator(".frame img")
    expect(img).to_have_attribute("src", old[0]["url"])
    assert img.get_attribute("width") is None and img.get_attribute("height") is None


# ------------------------------------------------------------------ 8. adding several photos


NOT_A_PHOTO = "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP."


def bulk_requests(rv: Reverie) -> list[int]:
    """How many files each request to the bulk route has carried so far."""
    return rv.bulk_counts


@pytest.fixture()
def rvb(rv) -> Reverie:
    """rv, counting the files in every bulk request and recording every toast."""
    rv.bulk_counts = []
    rv.page.on("request", lambda r: rv.bulk_counts.append((r.post_data_buffer or b"").count(b'name="files"'))
               if r.url.endswith("/api/photos/bulk") else None)
    rv.watch_toasts()
    return rv


def dated_jpeg(color, when: str | None) -> bytes:
    """A JPEG whose camera says it was taken `when` (EXIF "YYYY:MM:DD HH:MM:SS"), or no date."""
    from PIL import Image
    buf, im = io.BytesIO(), Image.new("RGB", (64, 48), color)
    exif = im.getexif()
    if when:
        exif.get_ifd(0x8769)[0x9003] = when
    im.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def test_the_album_can_be_sorted_by_the_date_taken_and_remembers_it(rvb):
    rv, page = rvb, rvb.page
    with page.expect_response(lambda r: r.url.endswith("/api/photos/bulk")):
        rv.choose_files([("1999.jpg", dated_jpeg((1, 1, 1), "1999:07:04 12:00:00")),
                         ("undated.jpg", dated_jpeg((2, 2, 2), None)),
                         ("1972.jpg", dated_jpeg((3, 3, 3), "1972:12:25 09:30:00"))])
        rv.modal_button("Add to the shoebox").click()
    expect(rv.prints).to_have_count(3)
    added = [p["id"] for p in rv.api("/api/photos")]  # newest added first: 1972, undated, 1999
    order = lambda: [el.get_attribute("data-print") for el in rv.prints.all()]
    assert order() == added
    sort = page.get_by_role("button", name="SORT BY DATE TAKEN")
    expect(sort).to_have_attribute("aria-pressed", "false")
    with page.expect_response(lambda r: r.url.endswith("/api/photos?order=taken")):
        sort.click()
    expect(sort).to_have_attribute("aria-pressed", "true")
    expect(sort).to_be_focused()
    taken = [added[0], added[2], added[1]]  # 1972, 1999, then the undated one
    expect(rv.prints.first).to_have_attribute("data-print", taken[0])
    assert order() == taken
    page.reload()
    rv.prints.first.wait_for()
    expect(page.get_by_role("button", name="SORT BY DATE TAKEN")).to_have_attribute("aria-pressed", "true")
    assert order() == taken
    page.get_by_role("button", name="SORT BY DATE TAKEN").click()
    expect(rv.prints.first).to_have_attribute("data-print", added[0])
    assert rv.csp_violations == [] and rv.requests_elsewhere() == []


def test_a_caption_can_be_changed_from_the_direct_screen(rvb):
    rv, page = rvb, rvb.page
    pid = rv.upload("first try")
    rv.open(pid)
    edit = page.get_by_role("button", name="EDIT CAPTION")
    edit.click()
    expect(rv.modal.locator(".modal-title")).to_have_text("Change the caption?")
    field = rv.modal.locator("#modal-input")
    expect(field).to_have_value("first try")
    expect(field).to_be_focused()
    # leaving it changes nothing
    rv.modal_button("Leave it as it is").click()
    expect(rv.modal).to_have_count(0)
    expect(edit).to_be_focused()
    edit.click()
    rv.modal.locator("#modal-input").fill('grandma\'s "kitchen" <b>1974</b>')
    with page.expect_response(lambda r: r.request.method == "PATCH"):
        page.keyboard.press("Enter")
    expect(page.locator(".direct-header .hand")).to_have_text('grandma\'s "kitchen" <b>1974</b>')
    expect(page.locator("#edit-caption")).to_be_focused()
    assert page.locator(".direct-header b").count() == 0  # shown as text, never as markup
    rv.back_to_album()
    expect(rv.print_(pid).locator(".caption")).to_have_text('grandma\'s "kitchen" <b>1974</b>')
    page.reload()
    expect(rv.print_(pid).locator(".caption")).to_have_text('grandma\'s "kitchen" <b>1974</b>')
    assert rv.csp_violations == [] and rv.requests_elsewhere() == []


def test_adding_one_photo_that_is_already_there_says_so_and_adds_nothing(rvb):
    rv, page = rvb, rvb.page
    pid = rv.upload("the lake", color=(4, 5, 6))
    with page.expect_response(lambda r: "/api/photos?" in r.url) as info:
        rv.choose_file(name="copy.jpg", data=jpeg((4, 5, 6)))
        rv.modal_button("Skip").click()
    assert info.value.json()["duplicate"] is True and info.value.json()["id"] == pid
    expect(rv.toast).to_have_text("That photo is already in the shoebox, so it wasn't added again.")
    expect(rv.prints).to_have_count(1)
    expect(rv.print_(pid).locator(".caption")).to_have_text("the lake")


def test_adding_several_photos_at_once_with_a_duplicate_and_a_non_photo(rvb):
    rv, page, server = rvb, rvb.page, rvb.server
    known = jpeg((1, 2, 3))
    with page.expect_response(lambda r: "/api/photos?" in r.url):
        rv.choose_file(name="known.jpg", data=known)
        rv.modal_button("Skip").click()
    expect(rv.prints).to_have_count(1)
    assert page.locator("#file-input").evaluate("i => i.multiple")
    sneaky = "<img src=x onerror=window.__xss=1>.jpg"

    # "Not now" and Escape add nothing
    rv.choose_files([("a.jpg", jpeg((9, 9, 9))), ("b.jpg", jpeg((8, 8, 8)))])
    expect(rv.modal.locator(".modal-title")).to_have_text("Add 2 photos to the shoebox?")
    rv.modal_button("Not now").click()
    expect(rv.modal).to_have_count(0)
    rv.choose_files([("a.jpg", jpeg((9, 9, 9))), ("b.jpg", jpeg((8, 8, 8)))])
    rv.modal.wait_for()
    page.keyboard.press("Escape")
    expect(rv.modal).to_have_count(0)
    assert bulk_requests(rv) == [] and len(rv.api("/api/photos")) == 1

    rv.choose_files([
        ("lake-1.jpg", jpeg((10, 20, 30))), ("lake-2.png", png()), ("again.jpg", known),
        ("notes.txt", b"not a photo", "text/plain"), (sneaky, b"GIF89a not really a jpeg", "image/jpeg"),
    ])
    rv.modal.wait_for()
    expect(rv.modal).to_have_attribute("role", "dialog")
    expect(rv.modal.locator(".modal-title")).to_have_text("Add 5 photos to the shoebox?")
    expect(rv.modal).to_contain_text("A caption is optional. It goes on every one of them.")
    field = rv.modal.locator("#modal-input")
    expect(field).to_be_focused()
    expect(field).to_have_attribute("placeholder", "e.g. the summer at the lake")
    expect(rv.modal.get_by_role("button")).to_have_text(["Add to the shoebox", "Not now"])
    field.fill("the summer at the lake")
    with page.expect_response(lambda r: r.url.endswith("/api/photos/bulk")) as info:
        rv.modal_button("Add to the shoebox").click()
    body = info.value.json()
    assert [len(body[k]) for k in ("added", "duplicates", "skipped")] == [2, 1, 2]

    # one plain summary, and a quiet card naming what couldn't be used and why
    summary = "Added 2 photos. 1 was already in the shoebox. 2 couldn't be used."
    expect(rv.toast).to_have_text(summary)
    assert rv.toast_texts() == ["Adding 5 photos… 0 so far", summary]
    assert page.locator("#toasts").get_attribute("role") == "status"
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("2 couldn't be used")
    expect(rv.modal).to_contain_text(summary)
    rows = rv.modal.locator(".unused li")
    expect(rows).to_have_count(2)
    expect(rows.nth(0).locator("div")).to_have_text(["notes.txt", NOT_A_PHOTO])
    expect(rows.nth(1).locator("div")).to_have_text([sneaky, NOT_A_PHOTO])
    # the file name is shown as text: it made no element and ran nothing
    expect(rv.modal.locator("img")).to_have_count(0)
    assert page.evaluate("window.__xss") is None
    expect(rv.modal_button("Close")).to_be_focused()
    rv.modal_button("Close").click()
    expect(rv.modal).to_have_count(0)
    expect(page.locator("#add-photo")).to_be_focused()

    # the album has the two new prints, captioned alike; the known photo was not added twice
    expect(rv.prints).to_have_count(3)
    expect(rv.prints.locator(".caption")).to_have_text(["the summer at the lake", "the summer at the lake", ""],
                                                       use_inner_text=True)
    assert bulk_requests(rv) == [5]
    assert server.rows("SELECT COUNT(*) AS n FROM photos")[0]["n"] == 3
    assert not page.locator(".spinner, [class*=spin], progress").count()


def test_many_photos_go_in_batches_and_a_dropped_connection_keeps_what_was_added(rvb):
    rv, page = rvb, rvb.page
    files = [(f"roll-{i:02}.jpg", jpeg((i * 11 % 256, i * 7 % 256, 40 + i))) for i in range(22)]
    # the page splits by count and by size, never one huge request
    assert page.evaluate("chunkPhotos(Array.from({length: 45}, () => ({size: 1000}))).map(c => c.length)") == [20, 20, 5]
    assert page.evaluate("chunkPhotos([50, 40, 30, 60, 90, 1].map(mb => ({size: mb * 2 ** 20}))).map(c => c.length)") \
        == [1, 2, 1, 1, 1]

    seen = []

    def drop_the_second(route):
        seen.append(1)
        route.abort("connectionreset") if len(seen) == 2 else route.continue_()

    rv.allow_console(r"ERR_CONNECTION_RESET")
    page.route(re.compile(r"/api/photos/bulk$"), drop_the_second)
    rv.choose_files(files)
    expect(rv.modal.locator(".modal-title")).to_have_text("Add 22 photos to the shoebox?")
    rv.modal_button("Add to the shoebox").click()
    summary = ("Added 20 photos. 2 were not sent. Reverie stopped answering. "
               "Check that Reverie is still running, then try again.")
    expect(rv.toast).to_have_text(summary)
    assert rv.toast_texts() == ["Adding 22 photos… 0 so far", "Adding 22 photos… 20 so far", summary]
    expect(rv.modal).to_have_count(0)            # nothing was unusable, so no second card
    expect(rv.prints).to_have_count(20)
    assert bulk_requests(rv) == [20, 2]
    assert len(rv.api("/api/photos")) == 20

    # choosing the same photos again is safe: only the two that never arrived are added
    page.unroute(re.compile(r"/api/photos/bulk$"))
    rv.choose_files(files)
    rv.modal_button("Add to the shoebox").click()
    expect(rv.toast).to_have_text("Added 2 photos. 20 were already in the shoebox.")
    expect(rv.prints).to_have_count(22)
    expect(rv.prints.locator(".caption")).to_have_text([""] * 22, use_inner_text=True)
    assert bulk_requests(rv) == [20, 2, 20, 2]
    assert not page.evaluate("state.adding")


def test_a_refused_batch_says_why_and_adds_nothing(rvb):
    rv, page = rvb, rvb.page
    rv.allow_console(r"status of 400 .*/api/photos/bulk")
    sentence = "That's more photos than Reverie can take in one go. Add up to 200 at a time."
    page.route(re.compile(r"/api/photos/bulk$"), lambda r: r.fulfill(status=400, json={"detail": sentence}))
    rv.choose_files([("a.jpg", jpeg((9, 9, 9))), ("b.jpg", jpeg((8, 8, 8)))])
    rv.modal_button("Add to the shoebox").click()
    expect(rv.toast).to_have_text(f"No photos were added. 2 were not sent. {sentence}")
    expect(rv.prints).to_have_count(0)


DROP = """([type, files, selector, text]) => {
  const dt = new DataTransfer();
  for (const f of files) dt.items.add(new File([new Uint8Array(f.bytes)], f.name, {type: f.type}));
  if (text) dt.setData("text/plain", text);
  const ev = new DragEvent(type, {dataTransfer: dt, bubbles: true, cancelable: true});
  document.querySelector(selector).dispatchEvent(ev);
  return ev.defaultPrevented;
}"""


def drag(page, kind: str, files=(), selector=".grid", text=None) -> bool:
    """Dispatch a drag event carrying real File objects; returns whether the page took it."""
    payload = [{"name": n, "bytes": list(b), "type": "image/jpeg" if n.endswith(".jpg") else "text/plain"}
               for n, b in files]
    return page.evaluate(DROP, [kind, payload, selector, text])


def test_photos_dropped_onto_the_album_are_added_the_same_way(rvb):
    rv, page = rvb, rvb.page
    tab = page.locator("#add-photo")
    two = [("porch.jpg", jpeg((70, 80, 90))), ("yard.jpg", jpeg((90, 80, 70)))]
    colours = "() => { const s = getComputedStyle(document.querySelector('#add-photo')); return [s.borderTopColor, s.color]; }"
    token = """n => { const d = document.createElement('i'); d.style.color = `var(${n})`; document.body.append(d);
               const c = getComputedStyle(d).color; d.remove(); return c; }"""
    resting = page.evaluate(colours)
    chrome_before = page.locator("body *").count()

    # holding files over the page only changes the add-photo tab, using existing colours
    assert drag(page, "dragover", two) is True
    expect(tab).to_have_class(re.compile(r"\bdrop\b"))
    assert page.evaluate(colours) == [page.evaluate(token, "--safelight"), page.evaluate(token, "--text")]
    assert page.locator("body *").count() == chrome_before
    page.evaluate("document.dispatchEvent(new DragEvent('dragleave', {bubbles: true}))")   # left the window
    expect(tab).not_to_have_class(re.compile(r"\bdrop\b"))
    assert page.evaluate(colours) == resting
    # dragged text is not photos: nothing reacts
    assert drag(page, "dragover", text="hello") is False
    expect(tab).not_to_have_class(re.compile(r"\bdrop\b"))

    # dropping several asks once, then adds them through the bulk route
    drag(page, "dragover", two)
    assert drag(page, "drop", two) is True
    expect(tab).not_to_have_class(re.compile(r"\bdrop\b"))
    expect(rv.modal.locator(".modal-title")).to_have_text("Add 2 photos to the shoebox?")
    with page.expect_response(lambda r: r.url.endswith("/api/photos/bulk")):
        rv.modal_button("Add to the shoebox").click()
    expect(rv.toast).to_have_text("Added 2 photos.")
    expect(rv.prints).to_have_count(2)
    expect(tab).to_be_focused()

    # dropping one is the same as choosing one: the caption card and the single-photo route
    assert drag(page, "drop", [("gran.jpg", jpeg((5, 50, 150)))], selector=".print") is True
    expect(rv.modal.locator(".modal-title")).to_have_text("A caption for this one?")
    rv.modal.locator("#modal-input").fill("mom's mother, 1967")
    with page.expect_response(lambda r: r.request.method == "POST" and "/api/photos?" in r.url):
        rv.modal_button("Add to the shoebox").click()
    expect(rv.prints).to_have_count(3)
    expect(rv.prints.first.locator(".caption")).to_have_text("mom's mother, 1967")

    # a non-photo in the drop is explained like any other
    drag(page, "drop", [("deck.jpg", jpeg((150, 50, 5))), ("list.txt", b"milk, eggs")])
    rv.modal_button("Add to the shoebox").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("One couldn't be used")
    expect(rv.modal.locator(".unused li div")).to_have_text(["list.txt", NOT_A_PHOTO])
    rv.modal_button("Close").click()
    expect(rv.prints).to_have_count(4)

    # while a card is open, and on the Direct screen, a drop is swallowed and adds nothing
    rv.choose_file(data=jpeg((1, 1, 1)))
    rv.modal.wait_for()
    assert drag(page, "dragover", two, selector=".modal") is True
    expect(tab).not_to_have_class(re.compile(r"\bdrop\b"))
    assert drag(page, "drop", two, selector=".modal") is True
    expect(rv.modal.locator(".modal-title")).to_have_text("A caption for this one?")
    page.keyboard.press("Escape")
    rv.open(rv.api("/api/photos")[0]["id"])
    assert drag(page, "drop", two, selector=".direct-grid") is True
    expect(rv.modal).to_have_count(0)
    assert len(rv.api("/api/photos")) == 4
    assert bulk_requests(rv) == [2, 2]


# ------------------------------------------------------------------ 9. nothing leaves; the policy holds


def test_the_four_typefaces_come_from_this_server_and_are_applied(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("the year of the train set")
    rv.open(pid)            # between them the album and Direct use all four families
    rv.back_to_album()
    page.wait_for_function("""want => { const got = new Set([...document.fonts]
        .filter(f => f.status === 'loaded').map(f => f.family.replace(/["']/g, '')));
        return want.every(f => got.has(f)); }""", arg=list(FONT_FAMILIES))
    page.evaluate("document.fonts.ready.then(() => true)")
    assert page.evaluate("[...document.fonts].filter(f => f.status === 'error').length") == 0
    # The faces the screens have used so far are in. (check() also says yes for a family
    # that does not exist, so the loaded faces above and the widths below carry the proof.)
    for spec in ('16px "Young Serif"', '16px "Instrument Sans"', '16px "Space Mono"', '700 16px "Space Mono"', '16px "Caveat"'):
        assert page.evaluate("f => document.fonts.check(f)", spec), spec
    for family, weights in (("Young Serif", [400]), ("Instrument Sans", [400, 500, 600]),
                            ("Space Mono", [400, 700]), ("Caveat", [500, 600])):
        for w in weights:   # every weight the stylesheet declares can be loaded, used yet or not
            spec = f'{w} 16px "{family}"'
            assert page.evaluate("f => document.fonts.load(f).then(faces => faces.length)", spec) >= 1, spec
            assert page.evaluate("f => document.fonts.check(f)", spec), spec
        # and it really draws differently from the fallback it would otherwise get
        fallback = "serif" if family == "Space Mono" else "monospace"
        widths = page.evaluate("""([fam, fb]) => { const c = document.createElement('canvas').getContext('2d');
            const w = f => { c.font = f; return c.measureText('Reverie, the shoebox from the attic 1967').width; };
            return [w(`40px "${fam}", ${fb}`), w(`40px ${fb}`)]; }""", [family, fallback])
        assert abs(widths[0] - widths[1]) > 1, (family, widths)
    # what the page itself asks for, on real elements
    used = page.evaluate("""() => Object.fromEntries(['.wordmark', '.tagline', '.tab', 'body'].map(
        s => [s, getComputedStyle(document.querySelector(s)).fontFamily.split(',')[0].replace(/["']/g, '')]))""")
    assert used == {".wordmark": "Young Serif", ".tagline": "Caveat", ".tab": "Space Mono", "body": "Instrument Sans"}
    # every font file the page asked for came from this server, as a font, cacheable for a year
    asked = sorted({u for u in rv.request_urls if "/fonts/" in u})
    assert {u.rsplit("/", 1)[1].split("-")[0] for u in asked} == {"youngserif", "instrumentsans", "spacemono", "caveat"}
    for url in asked:
        assert url.startswith(server.url + "/fonts/")
        r = page.request.get(url)
        assert r.status == 200 and r.headers["content-type"] == "font/woff2", url
        assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert r.body()[:4] == b"wOF2"
    assert not page.locator('link[href*="//"], script[src]').count()


def test_a_whole_session_asks_only_this_server_and_never_breaks_the_policy(rv):
    """Every screen and card, start to finish: each request is recorded, and so is anything
    the Content-Security-Policy refuses. The `launch` fixture checks the same two things
    after every other test too; this one walks the whole app in one go and says so."""
    page, server = rv.page, rv.server
    doc = page.request.get(server.url + "/")
    policy = doc.headers["content-security-policy"]
    import base64
    import hashlib
    [script] = re.findall(r"<script>(.*?)</script>", doc.text(), re.S)
    assert f"script-src 'sha256-{base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()}';" in policy
    assert policy.startswith("default-src 'none'; ")

    # album: one photo, then several at once with one that can't be used
    pid = rv.upload("the year of the train set", size=(800, 600))
    rv.choose_files([("a.jpg", jpeg((9, 9, 9))), ("b.png", png()), ("notes.txt", b"no", "text/plain")])
    rv.modal_button("Add to the shoebox").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("One couldn't be used")
    rv.modal_button("Close").click()
    drag(page, "dragover", [("c.jpg", jpeg((7, 7, 7)))])
    drag(page, "drop", [("c.jpg", jpeg((7, 7, 7)))])
    rv.modal_button("Skip").click()
    expect(rv.prints).to_have_count(4)
    # Direct: faces, a person card, a suggestion, every kind of choice
    server.seed_faces(pid, [{"name": "Mom", "l": 16, "t": 20, "w": 17, "h": 22}])
    rv.open(pid)
    page.locator(".face").click()
    expect(page.locator(".person-card")).to_have_count(1)
    page.locator("#suggest").click()
    expect(page.locator("#scene")).to_have_value(browser_server.SUGGESTION)
    page.locator('[data-occ="Christmas morning"]').click()
    page.locator('[data-era="Kodachrome 60s–70s"]').click()
    page.locator('[data-engine="restore"]').click()
    page.locator('[data-engine="sketch"]').click()
    page.locator('[data-takes="2"]').click()
    # developing, the takes drawer, a recipe card, keeping
    page.locator("#scene").fill("she looks up holdtake")
    rv.imagine()
    rv.wait_developing()
    server.release()
    rv.wait_takes(2)
    rv.takes.first.locator("[data-recipe]").click()
    rv.modal.wait_for()
    rv.modal_button("Close").click()
    rv.takes.first.hover()
    rv.takes.first.click()
    page.locator("#keep").click()
    expect(rv.toast).to_have_text("Kept. The print is live — the original stays untouched.")
    rv.print_(pid).hover()          # the live clip plays
    page.wait_for_function("id => document.querySelector(`[data-print='${id}'] video`).readyState >= 1", arg=pid)
    # a kept print: how it was made, then removing it and the question about the original
    rv.open(pid)
    page.locator("#kept-recipe").click()
    rv.modal_button("Close").click()
    page.locator("#remove-photo").click()
    rv.modal_button("Remove").click()
    expect(rv.modal.locator(".modal-title")).to_have_text("Delete the original too?")
    rv.modal_button("Keep the original safe").click()
    expect(rv.prints).to_have_count(3)

    assert rv.csp_violations == []
    assert not rv.blocked and rv.requests_elsewhere() == []
    paths = {u[len(server.url):] for u in rv.request_urls if u.startswith(server.url)}
    for kind in ("/", "/tokens.css", "/fonts.css", "/fonts/", "/api/photos", "/api/photos/bulk", "/media/thumbs/",
                 "/media/originals/", "/media/clips/", "/api/batches/"):
        assert any(p == kind or (kind.endswith("/") and len(kind) > 1 and p.startswith(kind)) for p in paths), kind
    assert len(rv.request_urls) > 30
    # nothing in the page is wired up with an inline handler or a javascript: link
    assert page.evaluate("""() => [...document.querySelectorAll('*')].flatMap(el => [...el.attributes]
        .filter(a => /^on/i.test(a.name) || /^\\s*javascript:/i.test(a.value)).map(a => a.name))""") == []


def test_the_policy_is_enforced_by_the_browser(rv):
    """The other tests see no violations; this one shows a violation would be seen, and
    that the policy stops what it is there to stop."""
    page = rv.page
    rv.expected_csp += ["script-src-elem", "script-src-attr", "img-src", "connect-src", "frame-src", "style-src-elem"]
    rv.allow_console(r"Content Security Policy|Content-Security-Policy")
    page.evaluate("""() => {
      const s = document.createElement('script'); s.textContent = 'window.__injected = 1'; document.body.append(s);
      document.body.insertAdjacentHTML('beforeend', '<button id="probe" onclick="window.__clicked = 1">x</button>');
      document.querySelector('#probe').click();
      new Image().src = 'https://elsewhere.invalid/pixel.png';
      fetch('https://elsewhere.invalid/collect', {method: 'POST', body: 'album'}).catch(() => {});
      const l = document.createElement('link'); l.rel = 'stylesheet'; l.href = 'https://elsewhere.invalid/x.css'; document.head.append(l);
      const f = document.createElement('iframe'); f.src = 'https://elsewhere.invalid/'; document.body.append(f);
    }""")
    want = {"script-src-elem", "script-src-attr", "img-src", "connect-src", "style-src-elem", "frame-src"}
    deadline = time.monotonic() + TIMEOUT_MS / 1000
    while {v["directive"] for v in rv.csp_violations} != want and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    assert {v["directive"] for v in rv.csp_violations} == want
    assert page.evaluate("[window.__injected, window.__clicked]") == [None, None]
    # Refused before anything was sent: the browser notes each attempt as a request that
    # failed on the policy, and none of them got as far as the network (rv.blocked).
    assert rv.blocked == []
    refused = {u for u, why in rv.request_failures if "csp" in why.lower()}
    assert set(rv.requests_elsewhere()) <= refused, (rv.requests_elsewhere(), rv.request_failures)
    rv.request_urls[:] = [u for u in rv.request_urls if u not in refused]
    page.locator("#probe").evaluate("b => b.remove()")


# ------------------------------------------------------------------ honest time estimates


def test_eta_wording_is_the_handoffs_and_says_when_it_is_a_guess(rv):
    """The line under the developing print, for each thing the server can say about a number."""
    eta = lambda *args: rv.page.evaluate("args => fmtEta(...args)", list(args))
    assert eta(240, "observed", False) == "ABOUT 4 MINUTES ON YOUR MACHINE"          # the handoff's two lines
    assert eta(60, "observed", True) == "ABOUT A MINUTE IN THE CLOUD"
    assert eta(240, "guess", False) == "ABOUT 4 MINUTES — A GUESS UNTIL THE FIRST ONE IS DONE"
    assert eta(60, "guess", True) == "ABOUT A MINUTE — A GUESS UNTIL THE FIRST ONE IS DONE"
    assert eta(200, "scaled", False) == "ABOUT 3 MINUTES ON YOUR MACHINE — WORKED OUT FROM OTHER SETTINGS"
    assert eta(20, "observed", False) == "UNDER A MINUTE ON YOUR MACHINE"
    assert eta(5, "guess", False) == "UNDER A MINUTE — A GUESS UNTIL THE FIRST ONE IS DONE"
    assert eta(89, "observed", False) == "ABOUT A MINUTE ON YOUR MACHINE"
    assert eta(720, None, False) == "ABOUT 12 MINUTES ON YOUR MACHINE"               # an older server: no basis
    assert eta(None, "guess", False) == ""


def test_first_take_says_the_model_is_loading_and_later_ones_are_timed_from_it(rv):
    page, server = rv.page, rv.server
    pid = rv.upload("first of the day")
    rv.open(pid)
    # nothing has been made on this server yet, and the page says so before anything is queued
    expect(rv.preflight).to_contain_text("Expect about 5 minutes in all, including loading the model, which "
                                         "happens only once. That is a guess until the first take is done.")
    page.locator("#scene").fill("the kettle steams holdload")
    page.locator('[data-takes="2"]').click()
    batch = rv.imagine()
    rv.wait_developing("LOADING THE MODEL")
    detail = page.locator("#dev-detail-text")
    expect(detail).to_have_text(re.compile(
        r"^TAKE 1 OF 2 · LOADING THE MODEL — SLOWER ONLY THIS ONCE · "
        r"ABOUT [89] MINUTES — A GUESS UNTIL THE FIRST ONE IS DONE$"))
    told = rv.api(f"/api/batches/{batch['batch_id']}")
    assert told["eta_basis"] == "guess" and 0 < told["eta_load_seconds"] <= 60
    assert [t["status"] for t in told["takes"]] == ["loading_model", "queued"]
    # no spinner, no new chrome: the same overlay, the same two links
    expect(rv.dev.locator("button")).to_have_text(["CLOSE — IT KEEPS DEVELOPING", "STOP MAKING THIS"])
    assert rv.dev.locator("svg, canvas, [class*=spin]").count() == 0

    server.release()
    rv.wait_takes(2)
    first, second = (json.loads(r["timings"])["stages"] for r in server.rows(
        "SELECT timings FROM clips WHERE batch_id=? ORDER BY created_at, rowid", (batch["batch_id"],)))
    assert first["loading_model"] > 0 and "loading_model" not in second  # only the first take paid for it

    # the model is loaded and takes like these have finished here: no guess, no loading
    server.hold_again()
    page.locator("#close-drawer").click()
    page.locator("#scene").fill("the kettle steams again holdtake")
    page.locator('[data-takes="1"]').click()
    page.locator('[data-takes="2"]').click()   # asks the pre-flight check again
    expect(rv.preflight).to_have_text(
        "2 takes at these settings need about 5.7 GB of graphics memory each (they're made one "
        "at a time); you have 7.5 GB free of 8.0 GB. Expect about a minute in all.")
    batch = rv.imagine()
    rv.wait_developing()
    expect(detail).to_have_text("TAKE 1 OF 2 · GENERATING 50% · UNDER A MINUTE ON YOUR MACHINE")
    told = rv.api(f"/api/batches/{batch['batch_id']}")
    assert (told["eta_basis"], told["eta_load_seconds"]) == ("observed", 0) and told["eta_seconds"] >= 10
    server.release()
    rv.wait_takes(2)


# ------------------------------------------------------------------ a labelled copy


def keep_a_take(rv, caption: str, **photo) -> tuple[str, str]:
    """A photo with one kept clip, back on the album. Returns (photo id, clip id)."""
    pid = rv.upload(caption, **photo)
    (clip,) = rv.make_takes(pid, 1)
    rv.takes.first.click()
    rv.page.locator("#keep").click()
    expect(rv.toast).to_have_text("Kept. The print is live — the original stays untouched.")
    return pid, clip


def what_ffmpeg_says(path) -> str:
    done = subprocess.run([browser_server.ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", str(path)],
                          capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
    return done.stderr.decode("utf-8", errors="replace")


def test_save_a_copy_downloads_a_labelled_file(rv):
    page, server = rv.page, rv.server
    pid, clip = keep_a_take(rv, 'grandma\'s "kitchen" — été')
    stored = server.clip_path(clip).read_bytes()
    exports = lambda: [u.split("/export")[1] for u in rv.request_urls if "/export" in u]

    rv.open(pid)
    link = page.locator("#save-copy")
    expect(link).to_have_text("SAVE A COPY")
    expect(page.locator("#kept-recipe ~ button")).to_have_text(
        ["WATCH FULL SIZE", "CHANGE THE LOOK", "SAVE A COPY", "DISCARD THE LIVE IMAGINING", "PUT IN AN ALBUM", "REMOVE FROM THE SHOEBOX"])
    link.click()
    rv.modal.wait_for()
    expect(rv.modal.locator(".modal-title")).to_have_text("Save a copy")
    expect(rv.modal).to_contain_text("The copy says it was imagined from a photograph. You can leave the "
                                     "visible line off; the file still says so inside.")
    expect(rv.modal.locator("button")).to_have_text([
        "Show “imagined from a photograph” in the corner", "Video (MP4)", "Looping GIF", "Not now"])
    mark = rv.modal.locator("#copy-mark")
    expect(mark).to_have_attribute("aria-pressed", "true")

    # Not now: nothing is asked of the server
    rv.modal_button("Not now").click()
    expect(rv.modal).to_have_count(0)
    assert exports() == []

    # the video, with the visible line (the default)
    link.click()
    with page.expect_download() as got:
        rv.modal_button("Video (MP4)").click()
    marked = got.value
    assert marked.suggested_filename == "grandma's kitchen — été.mp4"
    assert marked.url.startswith("blob:" + server.url)   # handed over by this page, from this server
    expect(rv.toast).to_have_text("The copy is ready. It says, inside and in the corner, that it was "
                                  "imagined from a photograph.")
    assert exports() == ["?format=mp4&mark=1"]
    report = what_ffmpeg_says(marked.path())
    assert "AI-generated imagining made with Reverie — not recovered footage" in report
    assert "made with Reverie from a still photograph" in report
    assert re.search(r"title\s+: grandma's \"kitchen\" — été", report)
    assert "Video: h264" in report and "64x48" in report
    expect(link).to_be_focused()

    # the same without the visible line: the file still says so inside
    link.click()
    rv.modal.locator("#copy-mark").click()
    expect(rv.modal.locator("#copy-mark")).to_have_attribute("aria-pressed", "false")
    expect(rv.modal.locator("#copy-mark")).not_to_have_class(re.compile(r"\bon\b"))
    with page.expect_download() as got:
        rv.modal_button("Video (MP4)").click()
    plain = got.value
    expect(rv.toast).to_have_text("The copy is ready. Inside, the file says it was imagined from a photograph.")
    assert exports()[-1] == "?format=mp4&mark=0"
    assert "AI-generated imagining made with Reverie" in what_ffmpeg_says(plain.path())
    assert Path(plain.path()).read_bytes() != Path(marked.path()).read_bytes()

    # a GIF always shows the line, whatever the choice says
    link.click()
    expect(rv.modal.locator("#copy-mark")).to_have_attribute("aria-pressed", "true")   # each time starts with it on
    expect(rv.modal).to_contain_text("A GIF always shows the line. It has nowhere else to say it.")
    rv.modal.locator("#copy-mark").click()
    with page.expect_download() as got:
        rv.modal_button("Looping GIF").click()
    gif = got.value
    assert gif.suggested_filename == "grandma's kitchen — été.gif"
    assert exports()[-1] == "?format=gif&mark=1"
    assert Path(gif.path()).read_bytes()[:6] == b"GIF89a"
    expect(rv.toast).to_have_text("The copy is ready. It shows that it was imagined from a photograph.")

    # the kept clip itself is untouched, and the page loaded nothing it shouldn't
    assert server.clip_path(clip).read_bytes() == stored
    assert rv.csp_violations == [] and rv.requests_elsewhere() == []
    assert page.evaluate("document.querySelectorAll('a[download]').length") == 0

    # a photo with no kept clip has nothing to copy
    rv.back_to_album()
    rv.open(rv.upload("just a photo", color=(30, 60, 90)))  # another photo, not the same one again
    expect(page.locator("#save-copy")).to_have_count(0)


def test_save_a_copy_says_why_when_it_cannot(rv):
    page, server = rv.page, rv.server
    pid, clip = keep_a_take(rv, "the dock")
    rv.open(pid)
    server.clip_path(clip).unlink()   # the file went missing behind the app's back
    rv.allow_console(r"status of 404")
    page.locator("#save-copy").click()
    with page.expect_response(lambda r: "/export" in r.url) as info:
        rv.modal_button("Looping GIF").click()
    assert info.value.status == 404
    expect(rv.toast).to_have_text("This clip's file is missing from this computer, so a copy can't be made.")
    expect(page.locator("#save-copy")).to_be_focused()
    rv.assert_no_raw_exception_text()



@pytest.mark.parametrize("size", [(600, 900), (1600, 900), (1200, 900)], ids=["upright", "wide", "four-by-three"])
def test_the_whole_photo_is_shown_wherever_it_is_directed_or_developed(rv, size):
    """An upright or wide photo used to lose its top and bottom (or sides) to the 4:3 frame."""
    page, server = rv.page, rv.server
    pid = rv.upload("lake week", size=size)
    rv.open(pid)
    want = size[0] / size[1]

    def box_ratio(sel):
        # layout sizes, not bounding boxes: the developing print is tilted a degree
        return page.evaluate("""s => { const e = document.querySelector(s), i = e.querySelector('img');
            return {r: e.offsetWidth / e.offsetHeight, w: e.offsetWidth,
                    same: Math.abs(e.offsetWidth - i.offsetWidth) < 1 && Math.abs(e.offsetHeight - i.offsetHeight) < 1,
                    bottom: e.getBoundingClientRect().bottom, vw: innerWidth, vh: innerHeight}; }""", sel)

    page.wait_for_function("document.querySelector('.direct-photo img').complete")
    d = box_ratio(".direct-photo")
    assert abs(d["r"] - want) < 0.02 and d["same"], d      # the frame has the photo's shape: nothing is cut off
    assert d["w"] <= d["vw"] and d["w"] / d["r"] <= d["vh"] * 0.76   # and a tall photo still fits the screen

    page.locator("#scene").fill("the water glitters holdtake")
    rv.imagine()
    rv.wait_developing()
    v = box_ratio("#dev .dev-photo")
    assert abs(v["r"] - want) < 0.02 and v["same"] and v["w"] <= 300.5, v
    server.release()
    rv.wait_takes(1)
    t = box_ratio(".take-frame")
    assert abs(t["r"] - (1.5 if want >= 1 else 2 / 3)) < 0.02, t   # takes are made at 3:2 or 2:3
    assert t["bottom"] <= t["vh"] + 1, t                           # the drawer still fits
