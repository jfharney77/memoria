# Deferred actions

The 2026-09-11 improvement spec asks for some irreversible steps. They were staged, not
performed ("stage, don't destroy"). Everything they touch is committed in git, so each
deletion is recoverable from history once done. Run commands from the repo root
(`/home/john/fable5/memoria`).

## 1. Delete the stale root copies (spec item 1)

**What.** Remove `memoria.zip` and `SPEC (1).md` from the repo root.

**Why.** They are download artifacts that duplicate real project files. `CLAUDE.md` no
longer mentions them, so until they are removed they are unexplained clutter.

**Check first.**
```bash
diff "SPEC (1).md" memoria/SPEC.md && echo "spec identical"
unzip -l memoria.zip          # 14 files, an Aug 21 snapshot older than memoria/
git log --oneline -- memoria.zip "SPEC (1).md"   # confirm both are in history
```
The zip's `app.py`, `index.html` and `requirements.txt` are older than the live copies, and
it lacks `describe.py`, `prompts.py` and `style.py`, so nothing in it is newer.

**Do.**
```bash
git rm memoria.zip "SPEC (1).md"
git commit -m "Remove stale root copies of memoria.zip and SPEC (1).md"
```

## 2. Remove legacy upload copies after they are adopted (spec item 3)

**What.** Delete the pre-existing uploads in `memoria/data/photos/` (currently one file,
`495fbc3b8c7b.jpg`) once the app has copied them into the content-addressed
`memoria/data/originals/` store.

**Why.** Item 3 wants every original in one immutable, content-addressed store. On startup
`adopt_legacy_photos()` copies each legacy upload into that store and points the database at
the copy, but it deliberately does not delete the old file. Until the old files are removed,
each legacy photo exists twice. That is safe, just untidy. `data/` is not in git, so this
deletion cannot be undone from history. Make a backup first.

**Check first.** Start the app once so the adoption runs, then:
```bash
cd memoria
cp -a data ~/memoria-data-backup-$(date +%F)           # data/ is gitignored: back it up
sqlite3 data/memoria.db "SELECT id, filename, sha256, original FROM photos WHERE original IS NULL;"
# ^ must print nothing: every photo points at the store
for f in data/photos/*; do
  h=$(sha256sum "$f" | cut -d' ' -f1)
  ls data/originals/${h:0:2}/$h.* >/dev/null && echo "adopted: $f"
done
# every legacy file must print "adopted"
```

**Do.**
```bash
cd memoria && rm data/photos/*        # keep the empty dir; the /media/photos mount expects it
```

## 3. Delete the unpacked handoff zip (spec item 5)

**What.** Remove `design_handoff_reverie/New app UX design.zip`.

**Why.** Item 5 says to unpack the zip and delete it so the handoff has one copy. Its five files
are already unpacked. They are byte-identical to the files now in `design_handoff_reverie/`
(the doubled directory was flattened with `git mv`), so the zip is a redundant copy.

**Check first.**
```bash
tmp=$(mktemp -d) && unzip -q "design_handoff_reverie/New app UX design.zip" -d "$tmp"
diff -r "$tmp/design_handoff_reverie" design_handoff_reverie \
  -x README.md -x "New app UX design.zip" && echo "dc.html files identical"
diff <(tail -n +9 design_handoff_reverie/README.md) "$tmp/design_handoff_reverie/README.md" \
  && echo "README identical apart from the read-only notice"
git log --oneline -- "design_handoff_reverie/New app UX design.zip"   # in history
```
(The README gained an 8-line read-only notice at the top, so it is compared without that header.)

**Do.**
```bash
git rm "design_handoff_reverie/New app UX design.zip"
git commit -m "Remove handoff zip; its contents are unpacked in design_handoff_reverie/"
```
