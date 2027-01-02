# Reopen photos in their clip's era

Approved idea `memoria-0101-3` (2027-01-01).

## Critique

The era stays on whatever was picked last, on any photo. Open a Kodachrome clip after working on a
camcorder one, and the preview, the date stamp and the next take are all camcorder.

## Current state (main at f03521b)

- `openPrint()` takes the occasion from the photo's clip, and leaves `state.era` as it was.

## Spec

1. Opening a photo sets the era from the kept clip, else from its latest take.
2. An era picked on that photo and not used yet wins (`2027-01-01_2203_keep-typed-scene.md`).
3. A photo with no takes opens in the era used last, as today. So does a clip whose look was taken
   off, or whose era this version doesn't know.

## Acceptance

- Two photos with clips in different eras each reopen in their own.
