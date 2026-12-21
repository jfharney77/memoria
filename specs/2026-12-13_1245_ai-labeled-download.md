# Download a kept clip labeled as AI-made

Approved idea `memoria-1213-2` (2026-12-13).

## Critique

SPEC.md's ethics note says AI-enhanced media should be labeled when it is shared. Today
the only way to get a clip out is to save the `/media/clips/<id>.mp4` file the album
plays. That file has a random name and nothing in it says a model made it, so a clip sent
to family reads as a home video of something that never happened.

## Current state

- Kept clips are served from `/media/clips/` as `<clip id>.mp4`, with no metadata.
- The Direct view shows `HOW THIS WAS MADE` for a kept clip; there is no download.

## Spec

1. `backend/labeling.py` (no FastAPI import) has `label_clip(src, dest, info, visible)`.
   - It always writes the label into the file's metadata: `title` (the caption followed
     by "(AI-imagined)"), and `comment` and `description` with one plain sentence:
     "AI-generated video, imagined by Memoria from a still photo. The motion did not
     happen as shown." followed by the model and the date the take was made.
   - With `visible=True` it also burns a small mark, "AI-IMAGINED", into the bottom-left
     corner of every frame. The mark is drawn with Pillow into a PNG and laid over the
     video with ffmpeg's `overlay`, so it doesn't depend on ffmpeg being built with
     font support. This re-encodes the video (libx264, crf 18); audio, if any, is copied.
   - With `visible=False` the streams are copied untouched (`-c copy`) and only the
     metadata changes.
   - It only ever reads `src` and writes `dest`; the kept clip in `clips/` is unchanged.
   - Sharing sites often strip metadata, which is why the visible mark is the default.
2. `GET /api/clips/{id}/download?mark=visible|file` (default `visible`) returns the
   labeled copy as an attachment named `<caption>-ai-imagined.mp4` (caption made
   filename-safe, `memory` when empty) and deletes the server's copy once it is sent.
   Only finished takes can be downloaded (400 otherwise, 404 for an unknown clip).
   When ffmpeg is missing or fails, the request fails with a plain sentence; it never
   falls back to the unlabeled file.
3. The Direct view's row of small links under a live print gets
   `DOWNLOAD, LABELED AS AI-MADE`, next to `HOW THIS WAS MADE`. It opens the existing
   quiet modal with two choices: "With a visible mark" (primary) and "Label in the file
   only", plus Cancel. No new screen or component.
4. CLAUDE.md's ethics note points at this path as the way to share a clip.

## Acceptance

- A labeled copy's metadata, read back with ffmpeg, has the AI sentence in `comment`
  and `description` and "(AI-imagined)" in `title`.
- The file-only copy has the same number of frames and the same video packets as the
  source, and the source file is byte-for-byte unchanged.
- The visible copy differs from the source in its bottom-left corner and not in its
  top-right corner.
- The endpoint returns `video/mp4` with an `-ai-imagined.mp4` filename, 400 for an
  unfinished take, 404 for an unknown one, and leaves no temporary files.
- `tests/test_tokens.py` and the full suite pass.
