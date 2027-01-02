# Count this month's paid Restore takes

Approved idea `memoria-1231-3` (2026-12-31).

## Critique

Restore costs "a few cents per take", and nothing adds them up. Counting the takes still in the
album would miss the ones that were discarded, which were paid for too.

## Current state (main at f03521b)

- Takes live in `clips`; discarding one deletes its row. fal.ai reports no price to the app.

## Spec

1. A small table, `cloud_takes(clip_id, model, sent_at, made)`, gets a row as soon as a take has
   been sent to fal.ai. `made` is set when the take came back finished. Discarding a take or
   deleting its photo leaves the row.
2. On first start, finished Restore takes still in the album are written in. Ones discarded
   before this change are not known and not guessed.
3. `GET /api/cloud/month` returns `{month, sent, made}` for the current month, local time.
4. With Restore chosen, the Direct screen says `JANUARY SO FAR: 4 RESTORE TAKES SENT`, and how
   many of them didn't come back when that isn't zero.
5. It counts takes, not money. Prices differ by model and change, so the page points to
   fal.ai's own bill for the amount. Cloud sound (`AMBIENCE_BACKEND=fal`) is not counted.

## Acceptance

- Sent and failed takes count as sent; a take that failed before reaching fal.ai doesn't.
- Discarding a counted take changes nothing. Last month's takes aren't in this month's count.
