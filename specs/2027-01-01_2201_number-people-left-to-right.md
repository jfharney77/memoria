# Number people from left to right

Approved idea `memoria-1231-2` (2026-12-31).

## Critique

"Person 1" is whoever the detector was surest of, so the numbers jump around the photo.

## Current state (main at f03521b)

- `photo_faces()` numbers faces in the order the detector returns them, and caches that.

## Spec

1. New detections are numbered by the middle of each face, left to right, then top to bottom.
2. Photos already looked at are renumbered the next time they are opened, only when every face
   still has its automatic name. Once anyone has been renamed, that photo is left alone.

## Acceptance

- Three faces found right, left, middle come back as Person 3, 1, 2 by position, and stay so.
- A photo with a renamed face keeps its order and names.
