> **Read-only reference.** This handoff is a pinned snapshot of the Reverie design
> (unpacked from `New app UX design.zip`, received 2026-08-21). Don't edit these files to
> match the app; change the app to match them. Design tokens extracted from the prototype
> live in `memoria/frontend/tokens.css` (checked by `memoria/tests/test_tokens.py`), and
> dated screenshot comparisons against `Reverie Prototype.dc.html` live in
> `memoria/design_checks/` (run `memoria/scripts/visual_compare.py`). A new design session
> means a new handoff directory, not edits here.

# Handoff: Reverie — "Direct this Memory" flow + The Attic album

## Overview
Reverie (formerly Memoria) is a private, local-first living photo album: still photos become 5-second AI "imaginings" with motion, family voices, and era-appropriate sound. This handoff covers the core flow designed and validated in prototype: **The Attic (album) → Direct this Memory → developing state → The Takes drawer → back to album**.

Target codebase: the existing Memoria app (`FastAPI backend + single-page frontend`, see `SPEC-v2-nostalgia.md`). The backend generation stack (LTX-Video local / fal.ai cloud, job queue, SQLite) already exists; this design replaces `frontend/index.html`'s UI and extends the data model per spec v2 (eras, occasions, directions, tender flag).

## About the Design Files
`Reverie Prototype.dc.html` (and the three `Album *.dc.html` direction studies) are **design references created in HTML** — working prototypes showing intended look and behavior, not production code. Recreate them in the target frontend environment using its patterns. The prototype uses striped placeholder blocks where real photos/clips go; every placeholder's monospace label says what belongs there.

## Fidelity
**High-fidelity.** Colors, type, spacing, copy, and interaction choreography are final intent. Recreate pixel-faithfully. The chosen visual direction is **"Shoebox"** (direction C): scattered prints with paper borders, slight rotations, taped date labels, handwritten captions.

## Design Tokens

Colors:
- `--bg` #171310 (page, gradient to #1C1610 at 55%, 160deg)
- `--surface` #1E1811 (cards) / #241D15 (selected/raised) / #221C14 (person card)
- `--edge` #2C2620, inputs #322A1F
- `--paper` #F0EADD (print border); tender paper #E4DCCB
- `--ink-on-paper` #4A3E2E (captions), #3B3126 (titles), #8B7E66 (print metadata)
- `--text` #E9E2D5 · `--text-dim` #C9BFA9 · `--muted` #8C8375 / #A99878 · `--faint` #6B5D45
- `--safelight` #F2A33C (accent: LIVE badge, selection, primary buttons; on-accent text #1A1206)
- `--kraft` #C9A96B (tabs, handwritten accents, drawer border)
- `--tape` rgba(214,199,164,.88)
- `--red-stamp` #B5432E (date stamps, if slide-mount elements reused)
- Error #C4543A

Typography:
- Display: **Young Serif** 400 — h1 42px, section h2 26px, card titles 16–20px
- Body/UI: **Instrument Sans** 400/500/600 — body 14px, labels 13px, small 12.5px
- Technical: **Space Mono** — badges/stamps 9–11px, letter-spacing .08–.14em, uppercase
- Handwritten: **Caveat** 500/600 — captions 21px, flavor lines 20–24px, on-paper color #4A3E2E

Spacing & shape: page gutter 44px; card radius 10–12px, chips 999px, prints 0 (square paper); print padding 12px sides / 40px bottom (caption band); grid `repeat(auto-fill,minmax(250px,1fr))`, gap 44px×34px. Shadows: prints `0 10px 26px rgba(0,0,0,.55)`; tender prints lighter `0 5px 14px rgba(0,0,0,.4)` + 85% opacity.

Motion: LIVE pulse `opacity 1→.25`, 1.6s infinite; print hover un-rotates + scale(1.03), .2s; era filter crossfade .4s. **Respect `prefers-reduced-motion`: disable all animation/transitions.**

## Screens

### 1. The Attic (album)
- Header: "Reverie." (Young Serif 42, amber period) + Caveat tagline "the shoebox from the attic".
- Filter row styled as **index-card tabs** (Space Mono 12): active tab kraft #C9A96B with dark text, raised; inactive #241D15 with border, no bottom border; a 2px kraft rule runs under the row. Tabs filter the grid (occasions/eras).
- Print cards: paper #F0EADD, striped placeholder → real photo (4/5), rotation −2.2°…+2° (alternate signs), some offset `margin-top` 14–20px for scatter; optional tape label (86×26, Space Mono 9px date, ±3° rotation) overlapping top edge; Caveat caption centered in the 40px bottom band.
- Badges (top-left of photo, Space Mono 10, on rgba(18,16,14,.78)): `● LIVE` amber with pulsing dot; `DEVELOPING…` paper color; tender prints instead get bottom-left `◦ TENDER` on 60% scrim, quieter paper, reduced opacity, **no hover autoplay ever**.
- Live prints play their clip on hover/in-view (muted, loop); tender prints require explicit open.
- Empty state (not in prototype, from v1): "The tray is empty. Add a photo and watch the memory develop."
- Toast (fixed bottom-center, #241D15, kraft border, Space Mono 12) after keeping a take: "Kept. The print is live — the original stays untouched."

### 2. Direct this Memory
Two-column desktop layout: photo `1.15fr`, controls `minmax(360px,.85fr)`, gap 34px. Breadcrumb "← THE SHOEBOX" (Space Mono, kraft) + "Direct this memory" (Young Serif 26) + Caveat print caption.

Left (sticky): the print at 4/3 on paper, with:
- **Face outlines**: detected faces as absolute-positioned boxes (from backend bbox %). Untapped: 2px dashed rgba(242,163,60,.65), radius 6. Tapped: solid #F2A33C + `0 0 0 3px rgba(242,163,60,.25)` glow. Name chip centered below box (Space Mono 10; amber bg when active).
- **Live era preview**: the photo carries the selected era's CSS filter (see Era list) + an animated grain overlay (mix-blend overlay, opacity = era.grain × .5, stepped background-position animation, `pointer-events:none`). Filter transitions .4s when era changes.
- Paper footer: era stamp label (left, adds date for 90s camcorder) and "the original is never modified" (right), Space Mono 10 #8B7E66.

Right column (flex column, gap 22px), in order:
1. Empty hint (dashed border card): "Tap a face in the photo to give someone a direction — *what does she do next?*" — hidden once a face is tapped.
2. **Person cards** (one per tapped face, kraft-bordered #C9A96B on #221C14): name (Young Serif 17, #E9C98F) + CLEAR; textarea "What does {first name} do next?" with per-photo example placeholder; input "What does she/he say? (optional — spoken in their voice)".
3. **Scene card**: textarea "What happens in the scene?" placeholder "e.g. snow starts falling outside the window".
4. **Occasion pack** chips (pill 999px; selected = amber fill) + one-line pack description below (12px muted), e.g. Christmas morning: "Motion like unwrapping and twinkling lights · fire crackle, paper rustle, distant carols".
5. **Era picker**: 2-col grid of cards, each = 38px gradient swatch + label + Space Mono note. Selected: amber border on #241D15. Eras and their preview filters:
   - Kodachrome 60s–70s — "warm slide film, deep grain" — `sepia(.45) saturate(1.3) contrast(1.05)`, grain .5
   - Faded 80s print — "washed color, soft focus" — `sepia(.2) saturate(.75) brightness(1.08)`, grain .3
   - 90s camcorder — "tape softness, date stamp" — `saturate(1.1) contrast(1.12) hue-rotate(-6deg)`, grain .4
   - Disposable 2000s — "hard flash, cool cast" — `saturate(1.2) brightness(1.1) contrast(1.15)`, grain .25
   (Production: these become ffmpeg filter chains in `generation/style.py`; the CSS filters are the *preview* approximation.)
6. **Engine choice**, 2 cards, honest framing (selected = amber border):
   - **Sketch** — "Soft and dreamlike, like a memory half-recalled. Made on this computer — nothing leaves it." — `LOCAL · ~4 MIN · FREE`
   - **Restore** — "Lifelike detail from a frontier model. Best saved for the keepers." — `CLOUD · ~1 MIN · A FEW CENTS PER TAKE`
7. Primary button, amber, full-width: "Imagine it — Sketch/Restore" (label follows engine).
8. Footer line, Space Mono 10 centered faint: "every result is an imagining of the moment — never recovered footage".

### 3. Developing state (overlay)
Full-screen scrim rgba(14,11,8,.94). Centered: a small print (300px, −1° rotation, faint amber glow `0 0 60px rgba(242,163,60,.12)`) whose image **brightens from 35% → 100% like a developing photo** as stages advance (sepia/contrast easing off); a 280×3px amber progress bar; pulsing amber dot + stage text (Space Mono 13):
1. "Reading the scene…" 2. "Imagining motion…" 3. "Adding the sounds of the day…" 4. "Developing the takes…"
Below: honest ETA ("ABOUT 4 MINUTES ON YOUR MACHINE" / "ABOUT A MINUTE IN THE CLOUD"). Production: stages map to real job states from `GET /api/jobs/{id}`; no spinner anywhere. The overlay must be dismissible (job continues in queue; print shows DEVELOPING… badge in album).

### 4. The Takes drawer
Fixed bottom drawer over the Direct screen: #1B1611, 2px kraft top border, `0 -20px 50px` shadow. Header: "The takes" (Young Serif 20) + Caveat "three imaginings of the moment" + CLOSE. 3-column filmstrip (max-width 980px), each take: 16/9 frame with era filter, `TAKE 01` label (Space Mono, amber), hover = video preview plays; selected take gets amber border + glow and label "✓ this one feels right". Footer: primary "Keep this imagining" (disabled/dim until a take is chosen, disabled label "Choose a take first"), secondary "Imagine again" (re-roll, same params), and faint note "nothing is kept until one feels right · the original stays untouched". Keeping returns to the album with the print now LIVE + toast.

## Interactions & Behavior
- Album print click → Direct view. **Tender prints**: interpose a deliberate confirmation before opening (prototype uses `confirm()`; production should use a quiet modal in the same visual language, e.g. "This one is marked tender. Open it?" with Open / Not now).
- Face tap toggles that person's card; CLEAR removes it. Cap directed subjects at 2 for local Sketch (per spec §3) — disable further face taps with a gentle note when at cap on local.
- Era change live-updates photo filter + grain + stamp.
- Imagine → developing overlay → takes drawer. Re-roll repeats generation.
- Nothing autoplays that wasn't asked for; no notifications, no streaks (anti-goals in `DESIGN-BRIEF.md`).

## State Management
Per prototype: `screen (album|direct)`, `activeFilterTab`, `selectedPrint`, `tappedFaces[]`, `directions{person → {action, line}}`, `scene`, `occasion`, `era`, `engine (sketch|restore)`, `jobStage`, `takes[]`, `selectedTake`, `keptClips{}`, `toast`. Data model + API per `SPEC-v2-nostalgia.md` §6 (`memories`, `directions`, `eras`, `occasions` tables; prompt compiler merges per-person actions with occasion/era templates).

## Assets
No image assets in this bundle — all imagery is striped CSS placeholders labeled with intended content. Fonts from Google Fonts: Young Serif, Instrument Sans, Space Mono, Caveat.

## Files
- `Reverie Prototype.dc.html` — the full working flow (canonical reference)
- `Album C Shoebox.dc.html` — chosen album direction, static study
- `Album A Darkroom.dc.html`, `Album B Light Table.dc.html` — rejected direction studies (kept for context; B's slide-mount + red date-stamp treatment may be reused for 60s–70s era styling)
- Source specs in `uploads/`: `SPEC-v2-nostalgia.md`, `DESIGN-BRIEF.md`, `SPEC (1).md`, existing code `uploads/memoria/`

## Not yet designed (do not improvise)
Takes-drawer mobile choreography, Reel builder/player, People ("The Who") + consent flows, The Years timeline, Hearth mode, Queue panel. These follow in later design sessions; the brief describes their intent.
