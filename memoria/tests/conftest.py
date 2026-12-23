"""Test setup: a throwaway data dir and no background worker.

backend.app reads MEMORIA_DATA and MEMORIA_NO_WORKER at import time, so they are
set here before anything imports it. Tests call app.run_job() directly.
"""
import io
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["MEMORIA_DATA"] = tempfile.mkdtemp(prefix="memoria-test-")
os.environ["MEMORIA_NO_WORKER"] = "1"
os.environ["MEMORIA_ALLOWED_HOSTS"] = "testserver,localhost,127.0.0.1"  # TestClient's host
os.environ.pop("FAL_KEY", None)


@pytest.fixture(scope="session")
def app_module():
    from backend import app
    # Importing the app loads the developer's backend/.env. A real fal.ai key or model
    # choice there must never reach the tests (they fake the cloud and assert on its absence).
    for name in ("FAL_KEY", "FAL_MODEL", "FAL_RESOLUTION", "FAL_AMBIENCE_MODEL",
                 "AMBIENCE_BACKEND", "VOICE_BACKEND", "VOICE_COMMAND"):
        os.environ.pop(name, None)
    return app


@pytest.fixture()
def client(app_module):
    from fastapi.testclient import TestClient
    return TestClient(app_module.app)


def make_jpeg(color=(180, 120, 90), size=(64, 48)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def upload(client):
    def _upload(color=(180, 120, 90), size=(64, 48), caption="test"):
        # again=1: a test that uploads the same colour twice still wants two photos
        r = client.post(f"/api/photos?caption={caption}&again=1",
                        files={"file": ("p.jpg", make_jpeg(color, size), "image/jpeg")})
        assert r.status_code == 200, r.text
        return r.json()
    return _upload
