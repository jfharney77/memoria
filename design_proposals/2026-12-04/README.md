# Reverie design proposals — 2026-12-04

Five mockups for screens the design handoff lists under "Not yet designed (do not improvise)"
or never mentions. **Nothing here is built or wired into the app.** They are for the owner to
approve or to pass to the designer. Each page is one self-contained HTML file that shows its
states side by side as labelled frames.

| Proposal | Page | Screenshot |
|---|---|---|
| Set aside | [set-aside.html](set-aside.html) | [shots/set-aside.png](shots/set-aside.png) |
| Tender | [tender.html](tender.html) | [shots/tender.png](shots/tender.png) |
| The Who (people, voices, consent) | [people.html](people.html) | [shots/people.png](shots/people.png) |
| The queue | [queue.html](queue.html) | [shots/queue.png](shots/queue.png) |
| Voices on the Direct screen | [voices-in-direct.html](voices-in-direct.html) | [shots/voices-in-direct.png](shots/voices-in-direct.png) |

Open a page straight from disk (it links `../../memoria/frontend/tokens.css` and Google Fonts).
To retake the screenshots: `/home/john/fable5/memoria/memoria/.venv/bin/python shoot.py`
(Chrome through Playwright, 1440 px wide, full height, reduced motion; a page over 6000 px
would also get per-frame crops, and none is that tall today).

## Read this first: two sources were missing

The handoff README points to `uploads/DESIGN-BRIEF.md` and `uploads/SPEC-v2-nostalgia.md`.
**Neither file is in the repository.** There is no `uploads/` directory, and the handoff zip
holds only the five files already unpacked. So nothing below is tied to the brief, and where
the task said "follow the brief", these proposals treat the brief as silent: they show the
cautious option and list the question as open. If the brief turns up, check these against it
first: the People section (consent, people who have died), tender, and the queue.

What the proposals do rest on:

- `design_handoff_reverie/README.md` (called "handoff" below) and `Reverie Prototype.dc.html`.
- `memoria/SPEC.md` §1 (Phase 2: naming people, a voice sample per person) and §7 (ethics note).
- `memoria/frontend/index.html` and `tokens.css` as read on 2026-12-04, and
  `memoria/backend/app.py` as it stood in the working tree that day. Both files had uncommitted
  changes from other work in progress, so re-check the API notes before building.

## How the mockups follow the design language

- Only `var(--…)` tokens from `memoria/frontend/tokens.css`: no raw colours, font sizes, radii or
  font stacks, and no custom properties defined in the pages. The one exception is the striped
  photo placeholders, whose stripe colours are the prototype's sample-photo data (the same six
  pairs `tests/test_tokens.py` exempts as content, not chrome).
- Shared pieces (header, tabs, prints, badges, person card, chips, quiet modal, toast, buttons,
  progress bar) are copied from `index.html`'s CSS. Each page's `<style>` starts with that shared
  block, then a short page-specific block.
- Controls are real `<button>`s with accessible names. Where the app uses a clickable `<span>`
  for a mono link, the mockups use `<button class="link-btn">` with the same look.
- Inside a frame, modals and toasts are positioned within the frame instead of the viewport, so
  one screenshot shows every state. That is the only structural difference from the app.
- No new tokens are needed. Two reuses are worth a designer's eye: the queue panel uses
  `--shadow-modal` (the takes drawer's `--shadow-drawer` points upward and suits only a bottom
  drawer), and the stalled take's border uses `--error`.
- People in example copy are the prototype's names (Mom, Dad, Grandma, Danny, 7) and "they".
  The proposals keep the app's "What do they say?" in place of the prototype's she/he.

## Decisions that cut across all five

- **Where the doors are.** The Who and The queue are mono links at the right of the album
  header. Set aside is a line under the last row of prints. None carries a count badge.
  Handoff, Interactions: "no notifications, no streaks".
- **The safe choice is the amber button.** In every destructive modal the amber button keeps
  things as they are, following the app's existing "Delete the original too?" modal.
- **Honest about what is imagined.** Copy says "imagined saying it" and "Dad never said those
  words", following the handoff footer line "every result is an imagining of the moment — never
  recovered footage".

---

## 1. Set aside — `set-aside.html`

**What it shows.** The door on the album; the Set aside page with three photos waiting; bringing
one back; deleting one original and deleting several; the page empty afterwards; and a changed
ending for the removal flow.

**Decisions.**

- A page of its own, reached from one quiet line under the album (fork A, recommended) and not a
  tab (fork B). The handoff says the tabs "filter the grid (occasions/eras)" (Screens §1); a
  set-aside photo is neither.
- Set-aside prints lie square, on the tender paper tone, slightly dimmed, so the page does not
  read as a second album. Each shows when it was set aside, with "Bring back" as the first action.
- Bring back has no confirmation, since nothing is lost. Its toast says the print returns as a
  still, because `DELETE /api/photos/{id}` already removed every imagining.
- Purge is always a quiet modal that lists the captions and states the number lost (handoff,
  Interactions: "production should use a quiet modal in the same visual language"; project
  CLAUDE.md: purge works "only when `confirm_count` equals the number of photos that will be
  lost"). **Fork:** A, the button names the number (what the app does today); B, the number must
  be typed first. **Recommended: A for one photo, B for more than one**, because the typed number
  is then the `confirm_count` the server checks, supplied by the person.
- Frame 6 proposes ending "Remove this print?" with a toast, and no longer following it at once
  with "Delete the original too?". Deleting then happens only on this page.

**Open questions.**

- Should removal stop asking about the original straight away (frame 6)? It changes a built flow.
- Should a tender photo be shown at all on this page, or only by caption?
- If a purge reports `files_left_behind > 0`, what should the toast say? Not drawn.

**API it relies on (verified in `app.py`).** `DELETE /api/photos/{id}` (sets aside, returns
`originals_pending` and `pending_photo_ids`; refuses with 400 while a take of the photo is being
made), `POST /api/photos/{id}/restore`, `POST /api/originals/purge` (`photo_ids`,
`confirm_count`; 409 on a wrong count), and `GET /api/originals/pending`.

**API gaps.**

- A list of set-aside photos **does exist** (`GET /api/originals/pending`), but it returns only
  `id` and `caption`. The page needs a thumbnail or URL, the photo's date, `removed_at` (stored,
  never returned) and `tender`.
- `GET /api/photos` has no count of set-aside photos, so the album cannot show the line under
  the grid without a second request. (`originals_pending` is a field of the `DELETE` response,
  not of `GET /api/photos`.)
- Setting a photo aside deletes its face rows, so names given to its faces are gone when it
  comes back. That matters once The Who exists.
- Upload de-duplication ignores set-aside photos, so the same photo can be added again while its
  first copy waits here; bringing the first back then gives two prints.

---

## 2. Tender — `tender.html`

**What it shows.** Marking a print tender from the Direct screen, with a modal that says what the
mark does; the Direct screen for a tender print and taking the mark off; marking at the moment a
photo is added; the album with tender prints beside ordinary ones; the existing open-it modal
for tone.

**Decisions.**

- The control is a mono link under the photo, beside "Remove from the shoebox". The app already
  keeps per-print actions there.
- Marking opens a modal with three plain lines taken from the handoff's own rules (Screens §1:
  "quieter paper, reduced opacity, no hover autoplay ever … tender prints require explicit open").
- Taking the mark off asks first, because a live print would start playing under the pointer
  again. Amber is on "Leave it tender".
- **Fork:** A, mark only on the Direct screen; B, also a checkbox line in the "A caption for this
  one?" modal. **Recommended: B**, so a photo known to be tender never sits unmarked in the album.
  The album gets no marking control in either option.
- The album is unchanged from the handoff. One rule is written down that the app already
  follows: a tender print shows only ◦ TENDER, never LIVE or DEVELOPING….

**Open questions.**

- Does tender mean "stays still" (handoff) or "not seen until asked for"? The second needs a
  veiled print, which is a new design.
- Should Restore ask again before sending a tender photo to the cloud?
- Already noted in `memoria/design_checks/2026-12-04/results.md`: the handoff README puts the
  badge bottom-left, the prototype top-left. The mockups follow the README, as the app does.

**API it relies on.** `GET /api/photos` returns `tender` for each photo.

**API gaps.** There is **no route that sets or clears `tender`**. The column exists and is read
in `GET /api/photos`, and nothing writes it (the tests set it with SQL). It needs something like
`PATCH /api/photos/{id}` with `{tender}`, and `POST /api/photos` would need a `tender` parameter
for fork B.

---

## 3. The Who — `people.html`

**What it shows.** Naming a face on the Direct screen; the list of people with the state of each
person's voice; the empty list and the "no voice model on this computer" notice; the two-step
consent flow for adding a voice; the answer when a person can't be asked; the consent record and
withdrawing it.

**Decisions.**

- An unnamed face asks "WHO IS THIS?" in place of "Person 2". Naming happens in the person card:
  chips for people already named, or a typed name. It is optional. The card says Reverie does not
  recognise faces, which is true today. SPEC §2.6 imagines suggesting "this looks like Mom";
  that is face recognition and is left as an open question.
- A person card on The Who states the voice in words: on file (with the consent sentence in
  handwriting), no voice, or can't be asked. SPEC §7: "Don't clone voices of people who haven't
  agreed".
- Adding a voice is two quiet modals. Step 1 says what a voice is used for, that the recording
  stays on the computer, and asks "Has Dad agreed to this?". Step 2 records who, when and how,
  takes the recording, and requires a tick that the person knows what it is for.
- **Fork:** A, separate fields that Reverie composes into the kept sentence; B, one free sentence
  (what `POST /api/voices` stores today). **Recommended: A**, because the record then always has
  a name and a date. The server accepts any text of 8 characters or more.
- Withdrawal deletes the recording at once and says plainly what it does not undo: takes already
  made keep their sound (the `DELETE /api/voices/{id}` docstring says the same).
- The recording cannot be played back from the page, matching the project rule that
  `data/voices/` is "not served over HTTP".

**Open questions (the first is the important one).**

- **A person who has died or cannot consent.** SPEC §7 covers people who have not agreed; it does
  not say what to do when the person can no longer be asked, and the brief was not available. The
  mockup shows the cautious reading: no voice is kept, and the card says "seen, not heard". The
  alternatives are a yes given while living, or a recorded family decision. This is the owner's
  call and is deliberately not decided here.
- **Children.** Who says yes for "Danny, 7", and does it lapse?
- Should Reverie ever suggest who a face is? The proposal says no.
- Should the owner be able to play the recording to check it? That needs a route the project
  currently rules out.
- When a voice is withdrawn, should takes that used it be offered for discarding in one step?

**API it relies on.** `GET /api/photos/{id}/faces` (boxes and a name per face), `GET /api/voices`
(`backend`, and per voice `name`, `consent`, `seconds`, `created_at`), `POST /api/voices`
(name, a 5–60 s recording, consent text of 8–500 characters; 409 if that name has a voice),
`DELETE /api/voices/{id}`.

**API gaps.**

- **No route names a face.** Detection stores "Person 1", "Person 2"; nothing updates
  `faces.name`.
- **No people table and no list of people.** A name belongs to one face on one photo. The page's
  "in 4 photos" and the name chips need people as records.
- A voice is tied to a person only by the first word-group of its name, lower-cased
  (`voice_key`: "Danny, 7" matches "danny"). Two people with one first name share a voice, and
  renaming a face detaches it.
- Consent is one free-text field. There is nowhere to store who, when and how separately, or
  "can't be asked", or that a voice was withdrawn and when.
- No route says which takes used a voice. Each take records the voiced names in
  `settings.sound.voices`, so it could be derived.
- Face names are deleted when a photo is set aside (see Set aside).

---

## 4. The queue — `queue.html`

**What it shows.** The panel open over the album with one take being made and others waiting; a
stalled take, before and after pressing stop; failed takes with their reasons; takes finished
while away; the stop-everything modal; the first take ever on a computer; the empty panel; the
door in its two states.

**Decisions.**

- A side panel in the takes drawer's materials. The handoff calls it a "Queue panel" and gives
  nothing else.
- No spinner (handoff, Screens §3: "no spinner anywhere"). Movement is the pulsing dot the
  handoff already uses for LIVE and the developing stage, plus the 3 px progress bar.
- Time is stated the way the app already states it ("ABOUT 3 MIN LEFT"), and each waiting take
  says when it starts. Two honesty rules are added: with no finished take to learn from, the
  time is labelled a guess (the server falls back to a fixed 4 minutes); with a stalled take, no
  total is given.
- The stalled and stopping wording is the developing overlay's, moved here. The failed reason is
  the stored plain sentence (`clips.error`), never `error_detail`.
- "Finished while you were away" is drawn as READY WHEN YOU ARE: takes that are done and neither
  kept nor discarded. It needs no record of what the person has seen and shows no "new" count.
  A tender print's takes ask before opening.
- The door never shows a number.

**Open questions.**

- Side panel, or a bottom drawer like the takes? Only the side panel is drawn.
- Should failed takes clear themselves after a while, or wait for "Clear"?
- "Stop" on a waiting group stops every take of that print. Is per-take stopping wanted there?
- Does the queue belong on the Direct screen too, or only on the album?

**API it relies on.** `GET /api/batches/{id}` and `GET /api/jobs/{id}` (`status`, `progress`,
`eta_seconds`, `stalled`, `error`), `POST /api/clips/{id}/cancel`, `POST /api/batches/{id}/cancel`,
`POST /api/clips/{id}/regenerate` ("Imagine again"), `DELETE /api/clips/{id}` ("Clear").
States: `queued`, `loading_model`, `generating`, `encoding`, `adding_sound`, `done`, `failed`,
`cancelled`.

**API gaps.**

- **No route lists the queue.** Status is per batch or per clip, and the page only knows the
  batch it started. `GET /api/photos` gives `developing` and each photo's latest clip, which is
  not enough to list takes in order across prints.
- **No stop-everything route.** The page would call the batch cancel once per batch.
- A take's JSON has no `started_at`, `finished_at` or last-progress time, so "finished today
  20:52" and "nothing for 12 minutes" cannot be shown. The columns exist.
- Nothing says whether an estimate comes from observed takes or from the fixed default.
- No route lists finished, unkept batches across prints.

---

## 5. Voices on the Direct screen — `voices-in-direct.html`

**What it shows.** The Direct screen with two people, one with a voice; all six states of the
line field; the alternative that hides the field; the recipe afterwards.

**Decisions.**

- The handoff's label reads "(optional — spoken in their voice)" for everyone (Screens §2,
  person cards). Today that is only true when a voice is on file under that name and a voice
  model is set up; otherwise the line is dropped from the sound with no notice
  (`sound.planned()`). The proposal makes the grey words and one line under the field say which
  case applies.
- **Fork:** A, keep the field and say the line won't be heard; B, hide the field when there is
  no voice. **Recommended: A.** The line is still sent to the video model
  (`prompts.py` adds `{name} says "{line}"`), so it changes the picture. The card says so:
  "It still shapes the moment".
- A voice that will be used shows its consent sentence each time, so the yes stays in view.
- One sentence above the Imagine button sums up what will be spoken, beside the existing
  pre-flight line.
- The recipe's SOUND row also lists lines that were written and not spoken, with the reason.

**Open questions.**

- **"Subtitled".** The placeholder in the handoff and the app is "a short line, subtitled".
  Nothing in the app draws subtitles. The mockups use "a short line". Build subtitles, or change
  the words?
- Is "imagined saying it" the right promise for Sketch, where lip movement is unreliable?
- State 6 (can't be asked) depends on the open question in The Who.

**API it relies on.** `GET /api/voices` gives the voice backend and every voice's name and
consent text, which is enough to work out states 1 to 5 in the page by the same first-name match
the server uses.

**API gaps.**

- Pre-flight (`POST /api/preflight`) reports memory and time only. The server can already work
  out the sound plan (`sound.planned()`); no route returns it.
- A take's `settings.sound` lists voiced names and failures, but not lines that were written and
  skipped for lack of a voice. With no sound backend at all it is absent, so the recipe cannot
  say a line went unspoken.
- State 6 needs the "can't be asked" record from The Who.
