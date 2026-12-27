"""GET /api/backup: the album as one zip, on a hand-built album so other tests' data
can't change the result."""
import io
import zipfile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from tests.test_album_check import Album, flip  # noqa: E402


@pytest.fixture()
def album(tmp_path, app_module, monkeypatch):
    a = Album(tmp_path / "data")
    a.p1, a.o1 = a.photo()
    a.c1, a.f1 = a.clip(a.p1, kept=1)
    a.v1, a.w1 = a.voice()
    monkeypatch.setattr(app_module, "DATA", a.root)
    staging = tmp_path / "staging"
    staging.mkdir()
    from backend import backup_download
    monkeypatch.setattr(backup_download, "staging_root", lambda: staging)
    a.staging = staging
    return a


def test_backup_downloads_a_zip_and_leaves_nothing_behind(client, album):
    r = client.get("/api/backup")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/zip"
    disposition = r.headers["content-disposition"]
    assert disposition.startswith("attachment;") and "memoria-backup-" in disposition
    assert r.headers["x-memoria-photos"] == "1"
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    assert zf.testzip() is None
    assert zf.read(album.o1.relative_to(album.root).as_posix()) == album.o1.read_bytes()
    assert "RESTORE.txt" in zf.namelist() and "memoria.db" in zf.namelist()
    assert not any(n.startswith("voices/") for n in zf.namelist())
    assert list(album.staging.iterdir()) == []


def test_damaged_original_is_a_409_sentence(client, album):
    flip(album.o1)
    r = client.get("/api/backup")
    assert r.status_code == 409 and "missing or damaged" in r.json()["detail"]
    assert list(album.staging.iterdir()) == []


def test_another_site_cannot_start_a_backup(client, album):
    r = client.get("/api/backup", headers={"sec-fetch-site": "cross-site"})
    assert r.status_code == 403
    assert list(album.staging.iterdir()) == []
    # this page's own link, and an address typed in, both work
    assert client.get("/api/backup", headers={"sec-fetch-site": "same-origin"}).status_code == 200
    assert client.get("/api/backup", headers={"sec-fetch-site": "none"}).status_code == 200
