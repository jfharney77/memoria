# Stop a stuck cloud take from blocking the queue

Approved idea `memoria-1224-2` (2026-12-24).

## Critique

One worker makes every take. If fal.ai stops answering in the middle of a call, the worker
waits inside that call, every other take waits behind it, and STOP MAKING THIS does nothing.

## Current state (main at f03521b), partly covers this

- Waiting for the result has a 15 minute limit (`FAL_TIMEOUT_SECONDS`) and notices a stop
  between status checks.
- Uploading the photo, submitting, each status check, fetching the answer and downloading the
  video are plain blocking calls with neither.

## Spec

1. Every call to fal.ai runs beside the worker, which checks once a second for a stop request
   and for the same overall limit. Either one ends the take at once, whatever the call is doing.
2. If a submit that was given up on answers late, its request is cancelled at fal.ai, so an
   abandoned take isn't left running on the bill.
3. The download is written under a temporary name and renamed, so a late one can't leave a file
   that looks finished.
4. A take that ran out of time says so: fal.ai took too long, Reverie went on to the next one,
   and fal.ai may still charge for it. Until now it blamed the internet connection.

## Acceptance

- With an upload, a submit, a status check or a download that never returns: the take fails at
  the limit, a stop request ends it within about a second, and the next take in line is made.
- A normal cloud take is unchanged.
