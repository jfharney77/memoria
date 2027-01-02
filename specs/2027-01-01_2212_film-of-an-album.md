# One film from an album's clips

Approved idea `memoria-1229-1` (2026-12-29).

## Critique

Ten kept clips of one Christmas can only be saved as ten files.

## Current state (main at f03521b)

- SAVE A COPY exports one clip (`generation/export.py`), labelled, with subtitles drawn in.

## Spec

1. With an album's tab open, MAKE A FILM stands beside the album's own links when it has two kept clips or
   more. It makes one MP4 of them, oldest photo first (the date taken, then the date added).
2. One size for the whole film, from the larger group: wide or tall, at the size most clips have.
   A clip of another shape is fitted whole on black, never cropped or stretched.
3. Each clip carries its subtitle and the line "imagined from a photograph", as SAVE A COPY draws
   them. The file's title is the album's name and its comment says it is AI-generated.
4. Clips with sound keep it, silent ones are silent. No music, titles or transitions.
5. Photos marked tender are left out unless asked for: the dialog says how many and offers them.
6. Made on this computer with ffmpeg, in the background of the request; stored clips are only read.
   The film waits in `data/clips/exports/` for a day like the other copies, and goes at once when
   one of its clips or photos is discarded, removed or changed.
7. `GET /api/albums/{id}/film?tender=0|1` is the download, `GET /api/albums/{id}/film/plan` says
   what would be in it.
8. `album_check` no longer calls these copies stray, and a backup leaves them out.

## Acceptance

- Clips of two shapes, one with sound, one silent, give one playable file whose length is their
  sum, in date order, with sound where there was some.
- Removing one of the photos removes the film from the disk.
- Fewer than two kept clips: no link, and a plain 409 from the route.
