"""Back up the shoebox from the command line (for a scheduled backup).

    cd memoria && python scripts/backup.py --out /mnt/usb/memoria-backups

Writes the same archive as the BACK UP THE SHOEBOX tab: a database snapshot plus every
original and clip, checked before this exits. Safe to run while the server is up; takes
still being made are left out. MEMORIA_DATA picks the data folder, as for the server.
"""
import argparse
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import backup  # noqa: E402

ACTIVE = ("loading_model", "generating", "encoding")


def busy_clips(db_path: Path) -> list[str]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            f"SELECT id, filename FROM clips WHERE status IN ({','.join('?' * len(ACTIVE))})",
            ACTIVE).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [fn or f"{cid}.mp4" for cid, fn in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Back up Memoria's photos, clips and database.")
    ap.add_argument("--out", required=True, help="folder to write the backup zip into")
    args = ap.parse_args(argv)
    data = Path(os.getenv("MEMORIA_DATA") or ROOT / "data")
    db_path = data / backup.DB_NAME
    if not db_path.exists():
        print(f"No database at {db_path}; set MEMORIA_DATA to the data folder.", file=sys.stderr)
        return 1
    dest = Path(args.out).expanduser().resolve() / backup.backup_name()
    m = backup.write_backup(data, db_path, dest, skip=busy_clips(db_path))
    print(f"{dest}\n{m['photos']} photos, {m['clips']} clips, {m['files']} files, "
          f"{m['total_bytes'] / 1e6:.1f} MB" + (f", {len(m['skipped'])} unfinished takes left out"
                                                if m["skipped"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
