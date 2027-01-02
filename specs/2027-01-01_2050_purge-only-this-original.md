# Delete only this photo's original

Approved idea `memoria-0101-1` (2027-01-01).

## Critique

Removing a print asks a second question, "Delete the original too?". If other photos were
removed earlier and kept safe, the button reads "Delete 3 photos forever" and deletes all
of them. Someone who only wants this one gone loses the others, and nothing brings them back.

## Current state (main at f03521b)

- `removePhoto()` sends every id in `pending_photo_ids` to `POST /api/originals/purge`.
- The endpoint already takes any subset of set-aside photos and checks `confirm_count`.

## Spec

1. The second question is about the photo just removed and nothing else. Its button is
   always `Delete 1 photo forever` and sends `{photo_ids: [this id], confirm_count: 1}`.
2. When other photos are set aside, the dialog says they are not touched.
3. The server is unchanged. Deleting several at once moves to the Set aside screen
   (`2027-01-01_2052_set-aside-screen.md`), where the photos can be seen first.

## Acceptance

- With one photo already set aside, removing a second and choosing Delete removes only the
  second photo's original. The first is still pending, its file is on disk, and it restores.
- Dismissing the dialog deletes nothing.
