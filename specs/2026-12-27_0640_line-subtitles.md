# Show the line a person says as a subtitle

Approved idea `memoria-1222-2`, rebuilt on the current `main` (John, 2026-12-26: "Yes to
both"). Replaces pull request 6, which was written for the older code.

## Critique

The Direct screen asks "What do they say?" and promises "a short line, subtitled". Nothing
shows a subtitle. With no voice set up (the default), the words a person typed are never
seen or heard again. `design_proposals/2026-12-04/README.md` raises the same question:
"Build subtitles, or change the words?" This builds them.

## Current state

- `directions[].line` is stored with every take and compiled into the prompt.
- `sound.add_sound()` speaks the lines that have a consented voice, one after another. It
  stores who spoke but not when.
- Clips play in three places: the album print and the takes drawer (both crop the video to
  their own frame), and PLAY WITH SOUND.
- A clip leaves the app through `GET /api/clips/{id}/export` (MP4 or GIF).

## Spec

1. New `backend/generation/subtitles.py`. `cues(directions, prompt, sound)` returns
   `[{text, start, end}]` with start and end as fractions of the clip.
   - Lines follow one another in the order people were directed and together cover the clip.
     They share it equally, unless every line was spoken: then each changes when the next
     voice starts. A single line stays up throughout.
   - Blank lines are skipped. The text is the line alone, with no name ("Person 1:" helps
     nobody).
   - A line is shown only while the take's prompt still has it, so a line edited out with
     "Tweak prompt" isn't shown over a clip that wasn't asked for it.
2. `add_sound()` records when each line was spoken (`sound.spoken`). Takes from before this
   fall back to equal shares.
3. The clip JSON gains `subtitles`. Nothing else is stored, so existing takes get theirs.
4. The stored clip is never changed. On the page the line is text over the video in the
   drawer and on a playing print, and text under the player in PLAY WITH SOUND, where the
   browser's controls would cover it. DETAILS and HOW THIS WAS MADE list the lines.
5. A copy (MP4 or GIF) has the line drawn into the picture, above "imagined from a
   photograph" when that shows. An MP4 with a line is re-encoded even without the visible
   mark; without a line that stays an exact stream copy.
6. Drawing uses the page's own font (Instrument Sans). It has no Polish, Cyrillic or
   Japanese letters, so a font on the computer is used when the line needs one. Emoji that
   font lacks are left out. If letters can't be drawn, making the copy stops with a sentence
   that says so, rather than dropping words.
7. The line input takes at most 200 characters, the most the voice will speak.

Not in this change: a page for adding voices, or any change to the "spoken in their voice"
wording (both are open in the design proposals).

## Acceptance

- Cue tests: none, one, several; blanks; order; a tweaked prompt; spoken timing, partly
  spoken, and running past the end; old or malformed rows.
- Copy tests with real ffmpeg: the line is there throughout, two lines swap at the right
  time, mark and line don't overlap, landscape, portrait and tiny clips, GIF, the stored
  clip untouched, no line means the same stream copy as before, a changed line makes a new
  copy.
- Browser test: the line in the drawer, on a playing print, and in DETAILS; two lines swap
  with the video.
