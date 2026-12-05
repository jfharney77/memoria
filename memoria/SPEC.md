# Memoria — a living photo album

A locally-hosted web application that turns still photos into "living memories": each photo can be enhanced with a ~5 second AI-generated video continuation of the action in the frame, and later enriched with voices for the people in it and ambient sound for the place it was taken.

---

## 1. Product vision

**Phase 1 (this build):** Photo album → pick a photo → generate a 5s video continuation → the album plays it back like an Apple Live Photo (hover/tap to animate).

**Phase 2:** Label people in photos (face detection + naming). Attach a short voice sample per person. Generate spoken lines in their voice, mixed into the clip.

**Phase 3:** Label places/scenes. Generate ambient soundscapes matched to the scene and time of day (beach at sunset, kitchen in the morning) and mux them under the video.

**End state:** Every photo in the album is optionally a living memory — motion + voices + ambience.

---

## 2. Model selection (as of mid-2026)

### 2.1 Image-to-video, on YOUR hardware (8 GB VRAM)

Your 8 GB card is the binding constraint. Video diffusion is VRAM-hungry because every frame lives in the latent tensor simultaneously. Realistic options:

| Model | Fit on 8 GB? | Notes |
|---|---|---|
| **LTX-Video (2B, distilled)** | ✅ Best fit | Lightricks' distilled 2B model is the lowest-barrier serious I2V model; runs on 8 GB and generates a 5s clip in minutes on consumer cards. Fastest iteration loop. Quality ceiling is lower than the big models — fine detail and complex motion suffer. **This is the default local backend.** |
| **Wan 2.1 (1.3B)** | ✅ Tight | Apache 2.0, runs on ~8 GB. The 1.3B variant is weaker at I2V than the 14B; use community I2V fine-tunes (e.g., Wan2.1-Fun-1.3B-InP) which accept a start image. |
| **Wan 2.2 TI2V-5B (quantized GGUF/FP8)** | ⚠️ Marginal | With aggressive quantization + CPU offload via ComfyUI it can squeeze into 8 GB, but generation is slow (10–30+ min/clip). Worth it as a "high quality overnight batch" option. |
| Wan 2.1/2.2 14B, HunyuanVideo, Mochi 1 | ❌ | Need 16–24 GB+ even quantized. |

**Recommendation:** ship with **LTX-Video distilled** as the interactive local engine, and an optional ComfyUI-based **Wan 2.2 5B quantized** path for a slower "high quality" queue.

### 2.2 Image-to-video, frontier (cloud API)

For photos that matter, a frontier hosted model will beat anything local on 8 GB by a wide margin — especially for faces, which is exactly what a memory app is full of. The app therefore has a pluggable **cloud backend**:

- **Google Veo** (via Gemini API / fal.ai) — top-tier I2V, can generate audio natively.
- **Kling** (via fal.ai / official API) — excellent human motion from a start frame.
- **Runway Gen-4 Turbo** — strong I2V, simple API.
- **Wan 2.2 14B hosted** (fal.ai, WaveSpeed, Replicate) — open-weights quality at API convenience, cheapest per clip.

The backend abstraction (`generation/video.py`) exposes `generate(image, prompt) -> mp4` and selects local vs. cloud per job, so you can iterate locally and "print" final versions in the cloud.

### 2.3 Fine-tuning for better memory continuation

Goal: make the model better at *your* people and *plausible mundane motion* (candles flicker, kids run, waves lap) rather than cinematic drama.

- **LoRA on LTX-Video or Wan 1.3B** is the realistic path. Training video LoRAs on 8 GB is painful but possible at low rank/resolution with `diffusion-pipe` or `finetrainers`; realistically, **rent a 24–48 GB GPU for a few hours** (RunPod/Vast, a few dollars) and train there, then run inference locally.
- Training data: 20–100 short clips of your family/typical scenes (phone videos you already have), captioned. A subject LoRA per frequently-photographed person dramatically improves identity preservation.
- Cloud alternative: some hosts (fal.ai) offer managed Wan LoRA training.

### 2.4 Voice cloning (Phase 2) — all fit in 8 GB

> **Update, 2026-12-04.** Chatterbox was retired upstream in August 2026 and `chatterbox-tts` pins older torch/transformers/diffusers, so it can't share the app's environment. `voice.py` is therefore pluggable: `VOICE_BACKEND=f5` (F5-TTS, in-process, CC-BY-NC weights) or `VOICE_BACKEND=command` (any engine in its own virtualenv). Qwen3-TTS's package also pins an older transformers. The list below is kept as originally written.

- **Chatterbox / Chatterbox-Turbo** (Resemble AI, MIT) — ~4 GB VRAM, zero-shot cloning from a short sample, current community favorite for quality. **Default.**
- **XTTS v2** — 4 GB, 6-second sample cloning, huge ecosystem, but abandoned upstream.
- **F5-TTS** — best prosody on long lines; a bit more setup.
- **Qwen3-TTS (0.6B/1.7B)** — 3-second cloning, multilingual, and the base models are explicitly designed for fine-tuning if you want a per-person fine-tuned voice.

### 2.5 Scene ambience (Phase 3)

> **Update, 2026-12-04.** `audio.py` implements three backends: Stable Audio Open 1.0 through diffusers (text-to-audio; gated on Hugging Face, needs `torchsde`), MMAudio from its own checkout (no pip package; its `numpy<2.1` pin conflicts with this environment), and MMAudio on fal.ai (`fal-ai/mmaudio-v2`). Stable Audio Open Small is not loadable through diffusers. Stable Audio 3 small-sfx (May 2026) looks promising but needs a local conversion step and is unverified here.

- **MMAudio** (Sony AI) — video-to-audio: give it the generated clip (plus an optional text prompt like "beach, gulls, evening") and it produces synchronized ambient sound. Has an official ≤8 GB VRAM mode. **Default**, because syncing to the video beats text-only generation.
- **Stable Audio Open / Open Small** — text-to-audio up to 47s, good for pure ambience beds; Small runs almost anywhere.
- Mux with `ffmpeg` (video + ambience + any voice lines, simple ducking).

### 2.6 Supporting models

- **Face detection/recognition (Phase 2 labeling):** InsightFace (buffalo_l) — fast, runs on CPU or a sliver of GPU; embeddings let you auto-suggest "this looks like Mom" across the album.
- **Auto-prompting:** a local VLM (e.g., Qwen2.5-VL-3B) or any hosted LLM writes the motion prompt from the photo ("a man mid-swing at a piñata, camera static, natural continuation of the swing"). The app ships with a template-based prompt builder and an optional LLM hook.

---

## 3. Architecture

```
┌────────────────────────────────────────────────┐
│  Browser (single-page app)                     │
│  album grid · live-photo playback · job status │
└──────────────┬─────────────────────────────────┘
               │ HTTP/JSON + media
┌──────────────▼─────────────────────────────────┐
│  FastAPI server (backend/app.py)               │
│  albums · photos · people · jobs REST API      │
│  SQLite metadata · files on disk               │
└──────────────┬─────────────────────────────────┘
               │ in-process job queue (1 GPU job at a time)
┌──────────────▼─────────────────────────────────┐
│  Generation workers (backend/generation/)      │
│  video.py  → LTX-Video local │ fal.ai cloud    │
│  voice.py  → Chatterbox (Phase 2)              │
│  audio.py  → MMAudio (Phase 3)                 │
│  mux via ffmpeg                                │
└────────────────────────────────────────────────┘
```

Key decisions:

- **Single-process, single GPU job at a time.** A tiny thread-based queue serializes GPU work; the UI polls job status. No Redis/Celery needed for a personal app.
- **Everything on disk, metadata in SQLite.** `data/photos/`, `data/clips/`, `data/voices/`. Portable, backup = copy the folder.
- **Backends are pluggable.** `VIDEO_BACKEND=local|fal` env var; each backend is one file implementing `generate()`.
- **The album degrades gracefully.** A photo without a clip is just a photo; with a clip it becomes a live photo (poster = original still, video plays on hover/tap).

## 4. Data model

- `photos(id, album_id, filename, caption, created_at)`
- `clips(id, photo_id, filename, prompt, backend, status, created_at)` — status: queued → running → done/error
- `people(id, name, voice_sample)` and `photo_people(photo_id, person_id, bbox)` (Phase 2)
- `places(photo_id, label, ambience_prompt)` (Phase 3)

## 5. API surface (Phase 1)

- `GET /api/photos` · `POST /api/photos` (multipart upload)
- `POST /api/photos/{id}/animate` `{prompt?, backend?}` → creates clip job
- `GET /api/jobs/{id}` → status/progress
- `GET /media/photos/{f}` · `GET /media/clips/{f}`

## 6. VRAM survival guide (local LTX-Video on 8 GB)

- fp16 weights + `enable_model_cpu_offload()` — text encoder and VAE hop off-GPU when idle.
- 704×480 (or 512×768 portrait), 121 frames @ 24 fps ≈ 5 s.
- VAE tiling on; attention slicing if you still OOM.
- Close browsers/games using the GPU; even 500 MB matters at this margin.

## 7. Ethics note

Voice cloning and animating real people is for *your own* memories with consent of the people involved. Don't clone voices of people who haven't agreed, and label AI-enhanced media when you share it.
