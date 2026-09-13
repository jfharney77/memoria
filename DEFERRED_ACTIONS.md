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
