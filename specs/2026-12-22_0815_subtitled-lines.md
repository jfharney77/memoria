# Show the line a person says as a subtitle

Approved idea `memoria-1222-2` (2026-12-22). Built on `claude/cancel-a-take` (pull request
4), because the subtitle has to go into the labeled download that pull request 2 adds.

## Critique

The Direct screen asks "What do they say?" and its input promises "a short line,
subtitled". Nothing shows a subtitle. The line only becomes `Mom says "Merry Christmas"`
in the prompt, and the video models here make silent clips, so the words a person typed
are never seen or heard again.

## Current state

- `directions[].line` is stored with every take (`clips.directions`) and compiled into the
  prompt by `prompts.compile()`.
- Clips play in two places: the album print (on hover) and the takes drawer (on hover).
  Both crop the video to their own frame (`object-fit: cover`), so text burned into the
  stored clip would be cut off at the sides of a print.
- A clip leaves the app only through `GET /api/clips/{id}/download` (`labeling.py`).

## Spec

1. New `backend/subtitles.py`, with no FastAPI import. `cues(directions, prompt)` turns the
   directed lines into `[{text, start, end}]`, where start and end are fractions of the
   clip (0 to 1), so they hold for 3 s, 5 s and cloud clips.
   - Lines are shown one after another in the order the people were directed, sharing the
     clip equally. A single line stays up for the whole clip.
   - Blank lines are skipped and runs of spaces collapsed. The text is the line alone,
     without a name: "Person 1:" would help nobody.
   - A line is only shown if the take's prompt still contains it. After "Tweak prompt", a
     line that was edited out or reworded is not shown over a clip that wasn't asked for it.
2. The clip JSON gains `"subtitles"`. Nothing new is stored, so takes that already exist
   get their subtitle too.
3. The stored clip is never changed. On the page the subtitle is text over the video, at
   the bottom of the frame: in the drawer it is there at rest (first line) and follows the
   video; on an album print it shows while the clip plays. "How this was made" lists the
   lines.
4. The download has the subtitle drawn into the picture, above the AI-IMAGINED mark, in
   both label modes: a downloaded file has no page to show it. A clip with a line is
   therefore re-encoded even for "label in the file only"; without a line that mode still
   copies the video untouched.
5. Drawing uses Pillow, like the mark, so ffmpeg needs no text support. Pillow's built-in
   font has no accented letters, so when it can't draw a line, a font on the computer that
   can is used. Emoji and other symbols no font has are left out. If letters can't be
   drawn, the download stops with a sentence saying so, rather than losing words silently.
6. The line input accepts up to 120 characters ("a short line").

Not in this change: the same label also says "spoken in their voice". That is Phase 2
(voice cloning, with consent) and is still not built.

## Acceptance

- Cue tests: none, one, two and three lines; blanks; order; a tweaked prompt that drops the
  line; takes with no stored directions or malformed ones.
- Download tests with real ffmpeg: a one-line clip has the subtitle at the bottom centre
  throughout; two lines swap halfway; mark and subtitle don't overlap; landscape and
  portrait; the source file is unchanged; no line keeps the exact stream copy; accents
  draw; a long line stays inside the frame.
- Endpoint tests (need `fastapi` and `httpx`): takes, batches and the album's kept clip
  carry `subtitles`; the download carries the line.
- `node --check` passes on the page's script and `tests/test_tokens.py` still passes.
