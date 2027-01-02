# Say plainly that Restore sends the photo to the cloud

Approved idea `memoria-1223-2` (2026-12-23).

## Critique

Sketch's card says "nothing leaves it". Restore's card says "Lifelike detail from a frontier
model" and, in small print, CLOUD. Nowhere does it say that a family photo is uploaded to
another company, or which one.

## Current state (main at f03521b)

- `video.cloud_copy()` sends fal.ai a re-encoded copy with no metadata, and the prompt.

## Spec

1. Restore's card says that a copy of the photo and your directions are sent to fal.ai.
2. With Restore chosen, one line above the Imagine button says the same, and that the copy
   leaves out the photo's date and place. It is not shown for Sketch.
3. No extra confirmation: the button is the choice.

## Acceptance

- The line shows with Restore chosen and not with Sketch, and a screen reader meets it before
  the button.
