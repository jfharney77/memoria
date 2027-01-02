# Find a photo by its caption

Approved idea `memoria-1230-3` (2026-12-30).

## Critique

With a few hundred prints, finding "grandma's kitchen" means scrolling.

## Current state (main at f03521b)

- The album filters by tab only.

## Spec

1. A search box in the album's header row, shown once the shoebox has more than 12 photos.
2. It filters the open tab as you type: every word must be somewhere in the caption, whatever the
   case or accents ("ete" finds "Été").
3. A line says how many were found, read out to screen readers. None: it says so, and names how
   many there are in EVERYTHING if the open tab is narrower.
4. Escape or CLEAR empties it. It stays while a print is opened and closed, and is not kept after
   a reload.
5. It happens in the page: captions aren't sent anywhere.

## Acceptance

- Typing keeps focus and caret while the prints change; words in any order match; clearing brings
  everything back.
