# Keep your typed scene when you leave a photo

Approved idea `memoria-1230-1` (2026-12-30).

## Critique

Type a scene, go back to the album to check another print, and the text is gone.

## Current state (main at f03521b)

- `openPrint()` clears the scene, the directions, the tapped people and the occasion every time.

## Spec

1. What was typed or picked for a photo (scene, who is tapped, what they do and say, occasion,
   era) is kept for that photo as it changes, and put back when the photo is opened.
2. It is kept in this browser (`localStorage`), for the 40 photos touched last. Nothing is sent
   to the server. A reload or a restart doesn't lose it.
3. Once takes are started, the words stay for next time but the occasion and era come from the
   clip (`2027-01-01_2206_reopen-in-clip-era.md`).
4. Clearing the boxes clears what is kept. Deleting a photo for good deletes it too.
5. A browser that refuses storage works as it does today.

## Acceptance

- Type, go back, open another photo (empty), return (all there), also after a reload.
- People come back tapped with their words, once the faces have been read.
