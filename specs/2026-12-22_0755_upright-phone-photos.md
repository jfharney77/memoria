# Keep sideways phone photos in the right video shape

Approved idea `memoria-1222-1` (2026-12-22). Built on `main`, independent of the open stack
(pull requests 1 to 4).

## Critique

A phone held upright usually stores the picture lying on its side and adds an EXIF
"orientation" note saying which way to turn it. Browsers follow the note, so the print
looks right in the shoebox. The video code doesn't: it picks the video's shape from the
stored pixels. An upright portrait becomes a landscape video, and everyone in it is
squashed flat and stretched wide.

## Current state

- `app._image_size()` returns `Image.open(...).size`, the stored size, with no EXIF turn.
  `video.resolve_settings()` picks landscape or portrait from it. A portrait phone photo
  stored as 4032×3024 gets 704×480.
- The local pipeline then loads the photo with diffusers' `load_image`, which *does* apply
  the EXIF turn, so an upright 3024×4032 picture is resized into 704×480.
- `describe._image_b64()` (SUGGEST ONE) sends the vision model the photo lying on its side.
- `_generate_fal()` (Restore) uploads the stored file and leaves the turn to the cloud
  model. Whether a given model follows the note isn't something this app controls.
- Face boxes are fine: `cv2.imread` applies the EXIF turn by default.

## Spec

1. New `backend/generation/upright.py`, using only Pillow:
   - `size(path)`: the photo's (width, height) as a person sees it. Orientations 5 to 8
     swap the stored sides. Unreadable EXIF counts as already upright.
   - `needs_turning(path)`: whether the note asks for any turn or mirror.
   - `turned_copy(path, dest)`: writes an upright JPEG without the note, for a reader that
     may not follow it. The original is only read.
2. `app._image_size()` uses `upright.size()`, so takes and the pre-flight check both get
   the right shape.
3. `describe._image_b64()` turns the photo before shrinking it.
4. `_generate_fal()` uploads an upright copy when the photo needs turning, from a temporary
   folder that is removed afterwards. A photo that is already upright is uploaded as
   stored, exactly as before.
5. A take keeps the settings it was made with. Regenerating an old, stretched take with its
   exact recipe gives the same shape again; "Imagine again" from the print gives the right
   one. (Recipes are promised to be exact, so they are not rewritten.)

Not in this change: a photo's proportions rarely match 704×480 or 480×704 exactly (a 3:4
photo is about 10% off), and the pipeline resizes rather than crops. That is a separate,
much smaller distortion that affects every photo.

## Acceptance

- For all eight EXIF orientations, `upright.size()` equals the size of the picture after
  Pillow's own `exif_transpose`.
- A portrait phone photo stored sideways resolves to 480×704 (352×512 small); a landscape
  one, and a photo with no EXIF, resolve as before.
- The picture sent to the vision model is upright.
- Restore uploads an upright copy of a sideways photo, the stored file otherwise, and
  leaves no temporary file behind, including when the cloud call fails.
- The original's bytes never change.
- Endpoint test (needs `fastapi` and `httpx` from `requirements-dev.txt`): a sideways
  upload is queued, and pre-flighted, with portrait settings.
