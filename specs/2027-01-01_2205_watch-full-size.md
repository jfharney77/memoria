# Watch a silent kept clip full size

Approved idea `memoria-0101-2` (2027-01-01).

## Critique

A kept clip with sound has PLAY WITH SOUND, which opens a player. A silent one can only be seen in
the small, cropped frame of the album, while hovering.

## Current state (main at f03521b)

- `hearKept()` is offered only when the clip has sound, in a 640 px dialog.

## Spec

1. Every kept clip has the link: `PLAY WITH SOUND`, or `WATCH FULL SIZE` when it is silent.
2. The player is as large as the window allows, shows the whole picture uncropped, and keeps the
   browser's own controls (full screen included). A silent clip loops.
3. With "reduce motion" on, it waits for a press of play.

## Acceptance

- A silent kept clip opens, whole and larger than in the album, with its subtitle under it.
