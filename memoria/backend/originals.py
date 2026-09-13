"""Uploaded photos are irreplaceable, so originals are immutable.

- Stored content-addressed: data/originals/<first 2 hex>/<sha256><ext>. The name
  is the hash of the bytes, so a changed file is detectable and duplicates share
  one file.
- Written once through a temp file, then chmod'ed read-only. Nothing else in the
  app opens them for writing; readers use plain read-only opens.
- Everything derived from a photo (clips, era re-encodes) lives in a separate
  outputs tree. guard_derivative() refuses any write target inside this store.
- Only delete_original() removes a file, and the app calls it only from the
  confirmed purge endpoint.
"""
import hashlib
import os
import stat
import tempfile
from pathlib import Path

READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


class OriginalsStore:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def relpath_for(self, sha: str, ext: str) -> str:
        return f"{sha[:2]}/{sha}{ext}"

    def path(self, relpath: str) -> Path:
        p = (self.root / relpath).resolve()
        if not p.is_relative_to(self.root):
            raise PermissionError(f"{relpath!r} is outside the originals store")
        return p

    def put(self, data: bytes, ext: str) -> tuple[str, str]:
        """Store bytes once. Returns (sha256, relpath). Re-uploading the same photo
        reuses the existing file and never rewrites it."""
        sha = hashlib.sha256(data).hexdigest()
        rel = self.relpath_for(sha, ext)
        target = self.path(rel)
        if target.exists():
            if sha256_file(target) != sha:
                raise RuntimeError(f"original {rel} no longer matches its hash")
            return sha, rel
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, READ_ONLY)
            os.link(tmp, target)  # fails rather than overwrites if it appeared meanwhile
        except FileExistsError:
            pass
        finally:
            os.unlink(tmp)
        return sha, rel

    def contains(self, path: str | os.PathLike) -> bool:
        return Path(path).resolve().is_relative_to(self.root)

    def guard_derivative(self, path: str | os.PathLike) -> Path:
        """Raise if a derivative is about to be written inside the originals store."""
        if self.contains(path):
            raise PermissionError(f"refusing to write a derivative into the originals store: {path}")
        return Path(path)

    def delete_original(self, relpath: str):
        """Permanent. Only for the confirmed purge path."""
        p = self.path(relpath)
        if p.exists():
            os.chmod(p, READ_ONLY | stat.S_IWUSR)
            p.unlink()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
