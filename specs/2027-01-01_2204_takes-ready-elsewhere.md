# Say when takes finish while you're elsewhere

Approved idea `memoria-1230-2` (2026-12-30).

## Critique

"CLOSE — IT KEEPS DEVELOPING" sends you away for minutes, and nothing tells you when it is done.
Opening another print even stops the page from following the first batch.

## Current state (main at f03521b)

- The page follows one batch. When it ends and you aren't on its print, the album is redrawn
  without a word.

## Spec

1. The page remembers every batch it knows is being made: ones started here, and ones the album
   shows as developing when it loads.
2. When one ends and its print isn't the one open, a toast names it: `The takes of “five whole
   candles” are ready.` or that they didn't develop. A batch that was stopped says nothing.
3. If the browser tab is in the background, the tab's title starts with `● Ready` until you come
   back, and the toast waits for you. That holds for the print you have open too.
4. No browser notification permission is asked for, no sound, no count.

## Acceptance

- Start a batch, close the overlay, stay on the album or open another print: the toast comes, once.
- With the takes drawer opening in front of you there is no extra toast.
