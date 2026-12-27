"""Albums (SPEC.md §4): the rules in backend/albums.py, on a bare SQLite connection.

One album per photo; removing an album never removes a photo. The routes are tested in
test_api_albums.py.
"""
import sqlite3

import pytest

from backend import albums


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    # the photos table as it was before albums existed
    c.execute("CREATE TABLE photos (id TEXT PRIMARY KEY, filename TEXT, created_at REAL,"
              " removed_at REAL, original TEXT)")
    albums.migrate(c)
    for i, removed in [("p1", None), ("p2", None), ("p3", 5.0)]:
        c.execute("INSERT INTO photos (id, filename, created_at, removed_at, original)"
                  " VALUES (?,?,?,?,?)", (i, f"{i}.jpg", float(i[1]), removed, f"aa/{i}.jpg"))
    yield c
    c.close()


def _err(fn, *args) -> albums.AlbumError:
    with pytest.raises(albums.AlbumError) as e:
        fn(*args)
    assert e.value.message and e.value.message.endswith(".")  # a plain sentence
    return e.value


def test_migration_adds_table_and_column_once(conn):
    albums.migrate(conn)  # idempotent
    assert "album_id" in {r[1] for r in conn.execute("PRAGMA table_info(photos)")}
    assert conn.execute("SELECT COUNT(*) FROM albums").fetchone()[0] == 0
    assert conn.execute("SELECT album_id FROM photos WHERE id='p1'").fetchone()[0] is None


def test_names_are_trimmed_bounded_and_unique_regardless_of_case(conn):
    a = albums.create(conn, "  Summers   at  the lake ")
    assert a["name"] == "Summers at the lake"
    assert _err(albums.create, conn, "   ").status == 400
    assert _err(albums.create, conn, None).status == 400
    assert _err(albums.create, conn, "x" * 61).status == 400
    assert albums.create(conn, "y" * 60)["name"] == "y" * 60
    assert _err(albums.create, conn, "SUMMERS AT THE LAKE").status == 409
    assert _err(albums.create, conn, "summers  at the lake").status == 409
    b = albums.create(conn, "Christmases")
    assert _err(albums.rename, conn, b["id"], "summers at the lake").status == 409
    # renaming an album to a new case of its own name is allowed
    assert albums.rename(conn, a["id"], "summers at the lake")["name"] == "summers at the lake"
    assert _err(albums.rename, conn, a["id"], "").status == 400
    assert _err(albums.rename, conn, "nope", "x").status == 404


def test_the_database_itself_refuses_a_second_name(conn):
    albums.create(conn, "Ballgames")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO albums (id, name, created_at) VALUES ('x', 'BALLGAMES', 0)")


def test_listing_counts_visible_prints_and_picks_newest_cover(conn):
    a = albums.create(conn, "Ballgames")
    for pid in ("p1", "p2"):
        albums.assign(conn, pid, a["id"])
    conn.execute("UPDATE photos SET album_id=? WHERE id='p3'", (a["id"],))  # set aside inside it
    albums.create(conn, "attic")
    rows = albums.listing(conn)
    assert [r["name"] for r in rows] == ["attic", "Ballgames"]  # by name, regardless of case
    assert rows[0]["count"] == 0 and rows[0]["cover"] is None
    assert rows[1]["count"] == 2  # p3 is set aside
    assert rows[1]["cover"]["id"] == "p2"


def test_assign_and_make_loose(conn):
    a = albums.create(conn, "Summers")
    albums.assign(conn, "p1", a["id"])
    assert conn.execute("SELECT album_id FROM photos WHERE id='p1'").fetchone()[0] == a["id"]
    albums.assign(conn, "p1", None)
    assert conn.execute("SELECT album_id FROM photos WHERE id='p1'").fetchone()[0] is None
    assert _err(albums.assign, conn, "nope", a["id"]).status == 404
    assert _err(albums.assign, conn, "p1", "nope").status == 404
    assert _err(albums.assign, conn, "p3", a["id"]).status == 404  # set aside: not moved


def test_filter_sql(conn):
    a = albums.create(conn, "Summers")
    albums.assign(conn, "p1", a["id"])
    def ids(album):
        where, args = albums.filter_sql(album)
        return [r[0] for r in conn.execute(
            f"SELECT id FROM photos WHERE removed_at IS NULL{where} ORDER BY id", args)]
    assert ids(None) == ids("") == ["p1", "p2"]
    assert ids(a["id"]) == ["p1"]
    assert ids(albums.LOOSE) == ["p2"]
    assert ids("nope") == []


def test_removing_an_album_keeps_every_photo(conn):
    a = albums.create(conn, "The sixties")
    albums.assign(conn, "p1", a["id"])
    conn.execute("UPDATE photos SET album_id=? WHERE id='p3'", (a["id"],))
    assert albums.remove(conn, a["id"]) == 2
    rows = conn.execute("SELECT id, album_id, original FROM photos ORDER BY id").fetchall()
    assert [(r["id"], r["album_id"]) for r in rows] == [("p1", None), ("p2", None), ("p3", None)]
    assert all(r["original"] for r in rows)
    assert conn.execute("SELECT COUNT(*) FROM albums").fetchone()[0] == 0
    assert _err(albums.remove, conn, a["id"]).status == 404
    # the name is free again
    assert albums.create(conn, "The Sixties")["name"] == "The Sixties"


def test_albums_module_does_not_need_fastapi():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(albums))
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"fastapi", "starlette", "pydantic", "backend"}
