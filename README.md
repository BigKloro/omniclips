<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img alt="OmniClips Studio" src="docs/assets/logo-light.svg" width="440">
</picture>

### Turn long streams and VODs into ready-to-post 9:16 clips — locally, for $0

Highlights, captions, smart vertical framing, and editor-ready exports for TikTok, YouTube Shorts and Instagram Reels.

[![Python](https://img.shields.io/badge/Python-3.10–3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-bridge-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-6-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-libass-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-c43e14.svg)](LICENSE)

[Demo](#-demo) · [Screenshots](#-screenshots) · [How it works](#-how-it-works) · [Quick start](#-quick-start) · [CLI](#-command-line) · [Configuration](#%EF%B8%8F-configuration)

</div>

---

## ✨ Overview

**OmniClips Studio** is a modular, 5-stage clipping workstation. Point it at a YouTube/Twitch VOD, a livestream, a local file, or your OBS replay buffer and it will:

1. **Find the moments worth clipping**: YouTube's *Most replayed* heatmap, audio energy and speech density, keywords, or an optional LLM.
2. **Download only those sections**, which cuts bandwidth by up to ~90% on long VODs.
3. **Transcribe, frame and caption** each clip for a 9:16 phone screen.
4. **Export** ready-to-post MP4s, `.ass`/`.srt` subtitles, and DaVinci Resolve (`.fcpxml`), Premiere Pro (`.xml`), OpenTimelineIO (`.otio`), Kdenlive (`.kdenlive`), and Shotcut (`.mlt`) projects for finishing touches.

It runs **100% locally by default** (no API keys, no token cost). Cloud LLMs such as Gemini are strictly opt-in. Heavy ML runtimes run in isolated virtual environments, so PyTorch and NumPy never fight.

## 🎬 Demo

<div align="center">
  <img src="docs/assets/demo.gif" alt="OmniClips Studio web UI demo: light and dark mode, curation modes, vertical framing, caption preview, Clip Studio safe zones, Running Tasks, and built-in guide" width="900">
  <br>
  <sub>Redesigned web workstation: Warm Studio Paper &amp; Creator Darkroom dark modes → 4 curation modes → vertical framing &amp; karaoke captions → Clip Studio safe-zone monitor → Running Tasks → built-in Guide.</sub>
</div>

## 📸 Screenshots

| Create (Warm Studio Paper light mode) | Create (Creator Darkroom dark mode) |
| :---: | :---: |
| <img src="docs/screenshots/create-desktop.png" alt="Create page in light mode with connected 4-mode curation switcher, source input, and sticky run summary" width="440"> | <img src="docs/screenshots/create-dark-desktop.png" alt="Create page in Creator Darkroom dark mode" width="440"> |
| **Clip Studio** (9:16 monitor + safe zones) | **Keyword supercut options** |
| <img src="docs/screenshots/studio-desktop.png" alt="Clip Studio with obsidian 9:16 reference monitor, TikTok safe-zone overlay, and segment timeline" width="440"> | <img src="docs/screenshots/supercut-options-desktop.png" alt="Keyword supercut options with interactive keyword tokens, lexicons, and toggles" width="440"> |

<details>
<summary><b>📖 Built-in Guide &amp; 📱 Mobile</b> (responsive bottom navigation + sticky launch bar)</summary>
<br>

<div align="center">
  <img src="docs/screenshots/guide-desktop.png" alt="Built-in Guide showing vertical framing examples and documentation" width="760">
</div>
<br>

| Create (dark) | Framing picker (light) | Clip Studio (dark) |
| :---: | :---: | :---: |
| <img src="docs/screenshots/create-mobile.png" alt="Mobile create page in dark mode" width="240"> | <img src="docs/screenshots/framing-mobile.png" alt="Mobile vertical framing picker" width="240"> | <img src="docs/screenshots/studio-mobile.png" alt="Mobile Clip Studio with safe-zone monitor" width="240"> |

</details>

> Video content in screenshots is blurred on purpose.

## 🚀 Features

### Four curation modes

| Mode | What you get | Cost |
| :--- | :--- | :--- |
| ⚡ **Auto Highlights** | The top-N viral moments cut into separate shorts | $0 |
| 📖 **One-Part Story** | One 15–120s clip from a time range or a described moment, optionally tightened by cutting silences or an AI narrative edit | $0 / optional LLM |
| #️⃣ **Keyword Supercut** | A reel of every time a word or phrase is said, with hit counter, sort order and profanity bleep | $0 |
| 🧩 **Topic Compilation** | A themed reel stitched from several videos (URL list or auto-discovered), with chapter badges and creator credits | optional LLM |

### Pipeline
- **Two-pass ingestion:** probe the *Most replayed* heatmap first (≈0 MB), then pull only the hot sections with `yt-dlp --download-sections`. Falls back to audio-first discovery or a full download.
- **Anti-hallucination ASR:** Demucs vocal isolation → Silero VAD → `whisper.cpp` / `faster-whisper` + `stable-ts` (`large-v3-turbo`) with deterministic decoding and a custom vocabulary file.
- **Smart 9:16 framing:** YuNet/Haar face detection, webcam-corner calibration, Rule-of-Thirds headroom, Kalman-smoothed tracking, and five layouts: split facecam, punch-in, blurred background, tracked 9:16, fullscreen.
- **Captions that survive the UI:** active-word highlighted `.ass` captions anchored to TikTok/Reels/Shorts safe zones, plus an auto-generated opening hook banner.
- **Broadcast audio:** two-pass −14 LUFS EBU R128 loudness, voice compression, and stem remixing.
- **Optional AI polish:** Real-ESRGAN upscaling and RIFE 60 fps interpolation.

### Workstation
- **Web UI** (React + Vite) with a single-line desktop masthead, responsive mobile bottom nav, **Warm Studio Paper light & Creator Darkroom dark mode** toggle (persisted + OS-aware), URL-synced tabs/jobs/clips, native `<dialog>` modals, live top-bar stage progress, OS/audio completion notifications, and a built-in **Guide**.
- **Clip Studio:** Obsidian 9:16 reference monitor with TikTok/Reels/Shorts safe-zone overlays, live watermark & outro preview, audio stem playback (`Rendered`, `Enhanced`, `Original`, `Voice only`, `Game audio`), trim-to-word, dead-air jump cuts, raw `.ass` editing, subtitle translation, quality check, and one-click social caption copy.
- **Running Tasks:** live monitor of active pipeline workers, spawned FFmpeg/`yt-dlp` subprocesses, OBS listener status, and one-click **Kill All Running Instances**.
- **Discovery Radar:** find trending VODs and live streams without an API key.
- **Scoreboard & Creator Taste:** log 24h/72h performance per clip, compare by framing/tier/hook, and feed views, watch retention, and Clip Studio edits back into bounded highlight scoring weights.
- **Exports & Packs:** MP4, `.ass`/`.srt`, compilation reel, multi-track **DaVinci Resolve** (`.fcpxml`), **Premiere Pro** (`.xml`), **OpenTimelineIO** (`.otio`), **Kdenlive** (`.kdenlive`) & **Shotcut** (`.mlt`) projects, plus shareable **OmniClips Packs** (`.ocpack.zip` / `.ocpack.json`).
- **OBS auto-clipping:** each replay-buffer save becomes a clip automatically (WebSocket v5).

## 🧭 How it works

```mermaid
flowchart LR
    subgraph SRC["Sources"]
        A1["YouTube / Twitch URL"]
        A2["Local video file"]
        A3["OBS replay buffer"]
        A4["Discovery Radar"]
    end

    subgraph PIPE["5-stage pipeline"]
        direction TB
        S1["1 · Ingest<br/>heatmap probe → section download"]
        S2["2 · Audio & ASR<br/>Demucs · VAD · Whisper"]
        S3["3 · Highlights & vision<br/>scoring · face tracking · framing"]
        S4["4 · Captions & assembly<br/>safe-zone .ass · FFmpeg · −14 LUFS"]
        S5["5 · Enhance & export<br/>upscale · 60 fps · NLE projects"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    subgraph OUT["Outputs"]
        O1["9:16 MP4 clips"]
        O2[".ass subtitles"]
        O3["Compilation reel"]
        O4["Kdenlive / Shotcut project"]
    end

    SRC --> S1
    S5 --> OUT
    OUT -. "review, trim, restyle, re-render" .-> STUDIO["Clip Studio (web UI)"]
    STUDIO -. "re-run single clip" .-> S4
```

<details>
<summary><b>System architecture</b></summary>
<br>

```mermaid
flowchart LR
    UI["React web UI<br/>(Vite · any device)"] -- "REST /api" --> BR["FastAPI bridge<br/>web/bridge.py"]
    BR -- "background tasks" --> ORC["Orchestrator<br/>orchestrator.py"]
    ORC --> ING["ingest/"] & AUD["audio/"] & VIS["vision/"] & ASM["assembly/"] & PST["post/"]
    AUD -. "isolated venvs" .-> V[".venvs/ demucs · whisper · pyannote"]
    ORC --> WS[("data/work<br/>JobManifest · media")]
    BR -- "media & manifests" --> WS
    CLI["CLI"] --> ORC
    OBS["OBS WebSocket"] --> ING
```

The web UI can run on the same machine (Vite proxy) or be hosted (e.g. on Vercel) and reach your local backend through an HTTPS tunnel such as Cloudflare Tunnel, ngrok or Tailscale.

</details>

## ⚡ Quick start

### Desktop app

The Windows (x64) and macOS (Apple Silicon) installers bundle Python, FFmpeg and `whisper-cli`, and use your GPU through Vulkan or Metal when there is one. The speech model (874 MB) downloads on first launch. Demucs, diarization, upscaling and RIFE still need the manual setup below.

To build an installer yourself, see [`installer/README.md`](installer/README.md). To run from source, continue here.

### Prerequisites

| Requirement | Notes |
| :--- | :--- |
| **Python 3.10–3.12** | with [uv](https://docs.astral.sh/uv/) (recommended) |
| **FFmpeg** | built with `libass` (`ffmpeg -filters \| grep ass`) |
| **Node.js 18+** | *optional* — needed for the web UI and legacy `editly` compilations (CLI compilations use native FFmpeg) |
| **Vulkan drivers** | *optional* — for Real-ESRGAN / RIFE |

> **Hardware note:** Runs 100% locally on CPU, NVIDIA, AMD, or Apple Silicon. Two-pass heatmap ingestion cuts long-VOD bandwidth by up to ~90% by downloading only peak sections.

### 1. Install the core

```bash
git clone https://github.com/BigKloro/omniclips.git
cd omniclips

uv venv .venv --python 3.11
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -e .

# optional extras
uv pip install -e ".[whisper-stable]"   # faster-whisper + stable-ts backend
uv pip install -e ".[gemini]"           # opt-in cloud LLM curation
```

### 2. Download the models & `whisper-cli`

**macOS / Linux (Bash/Zsh):**

```bash
mkdir -p bin/models
curl -L "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin" -o bin/models/ggml-large-v3-turbo-q8_0.bin
curl -L "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin" -o bin/models/ggml-silero-v5.1.2.bin
# optional: better face detection (falls back to a bundled Haar cascade)
curl -L "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -o bin/models/face_detection_yunet_2023mar.onnx
```

**Windows (PowerShell):**

```powershell
New-Item -ItemType Directory -Force bin/models | Out-Null
curl.exe -L "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin" -o bin/models/ggml-large-v3-turbo-q8_0.bin
curl.exe -L "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin" -o bin/models/ggml-silero-v5.1.2.bin
# optional: better face detection
curl.exe -L "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -o bin/models/face_detection_yunet_2023mar.onnx
```

Download the `whisper-cli` binary (`whisper-cli.exe` on Windows), v1.8.1 or newer, from [whisper.cpp releases](https://github.com/ggml-org/whisper.cpp/releases) and place it in `./bin/`. For optional binaries and isolated ML environments, see [Advanced setup](#-advanced-setup).

> **Demucs note:** `pipeline.enable_demucs` defaults to `true` in `config.yaml`. Create `.venvs/demucs` (see [Advanced setup](#-advanced-setup)) for vocal isolation and stem remixing, or set `pipeline.enable_demucs: false` to transcribe directly from source audio.

### 3. Start the backend and the web UI

```bash
# terminal 1: API bridge
uvicorn web.bridge:app --host 127.0.0.1 --port 8000

# terminal 2: web UI
cd frontend
npm install
npm run dev            # → http://localhost:5173
```

Open **<http://localhost:5173>**. The connection indicator in the top bar turns green when the backend is connected (toggle light/dark mode beside it). Then: **Create → pick a mode → attach a source → Launch pipeline**. The in-app **Guide** walks through every tool.

<details>
<summary><b>Using the hosted UI with your local backend (tunnel)</b></summary>
<br>

On Windows, `start_omniclips_tunnel.bat` starts the backend plus a Cloudflare quick tunnel. You can also do it by hand:

```bash
cloudflared tunnel --url http://127.0.0.1:8000
```

Click the connection button in the top bar, paste your `https://…trycloudflare.com` URL and access token, and press **Save and connect**. Remote tunnel access requires `https://` and `OMNICLIPS_API_TOKEN` (generated automatically by `start_omniclips_tunnel.bat`), and media links use short-lived HMAC-signed URLs rather than embedding the master token in query strings. To build a static UI for hosting, run `npm run build` (default API URL via `VITE_API_BASE_URL`, see `frontend/.env.example`). Allow extra frontend origins with `OMNICLIPS_CORS_ORIGINS`, and configure trusted reverse-proxy IPs with `OMNICLIPS_TRUSTED_PROXIES`.

</details>

## 💻 Command line

Everything in the web UI is also available from the CLI:

```bash
# Auto highlights from a VOD (two-pass ingestion by default)
python orchestrator.py --url "https://www.youtube.com/watch?v=VIDEO_ID"

# Local file
python orchestrator.py --local data/raw/sample.mp4

# One-part story from a time range
python orchestrator.py --url "…" --clip-mode one_part_story --range 01:12:00-01:15:30 --condense-mode local_dead_air

# Keyword supercut ($0)
python orchestrator.py --url "…" --clip-mode supercut_keywords --keywords "clutch,no way" --supercut-sort build_up

# Topic compilation across several videos
python orchestrator.py --clip-mode thematic_compilation --topic-prompt "GTA 6 camera theories" --urls URL1 URL2

# Discovery radar, performance scoreboard & Creator Taste
python orchestrator.py discover --query "GTA 6 gameplay" --mode vod
python orchestrator.py scoreboard report
python orchestrator.py taste status

# Shareable OmniClips Packs (bundle/apply caption styles, vocab, lexicons, publish rules)
python orchestrator.py pack list
python orchestrator.py pack apply gaming_hype_pack --mode merge
python orchestrator.py --local data/raw/sample.mp4 --pack gaming_hype_pack

# OBS auto-clipping
python -m ingest.obs_listener
```

<details>
<summary><b>Common flags</b></summary>
<br>

| Flag | Purpose |
| :--- | :--- |
| `--clip-mode` | `highlights` · `one_part_story` · `supercut_keywords` · `thematic_compilation` |
| `--crop-mode` | `split_facecam_gameplay` · `facecam_punchin` · `blurred_bg` · `vertical_9_16` · `fullscreen` |
| `--ingest-mode` / `--single-pass` | force `two_pass_heatmap`, `two_pass_audio` or a full download |
| `--max-clips`, `--hook`, `--creator` | clip count, opening hook text, creator credit |
| `--keywords`, `--lexicon`, `--supercut-sort`, `--no-counter`, `--censor-bleep` | supercut options |
| `--range`, `--topic-prompt`, `--condense-mode` | one-part story / compilation options |
| `--urls`, `--discover-topic`, `--discover-top` | multi-source compilation inputs |
| `--asr`, `--denoise`, `--diarize` | transcription backend and audio cleanup |
| `--upscale`, `--fps60`, `--compilation` | AI enhancement and compilation reel |
| `--pack` | apply an OmniClips Pack ID or file path ephemerally for this run |
| `--llm-model` | override the LLM model ID |
| `--live-from-start`, `--cookies`, `--force` | livestreams, YouTube cookies, ignore archive |
| `--only-publish-ready`, `--dry-run` | quality filter and planning-only run |

> **Cloud / VPS tip:** export Netscape-format cookies to `cookies.txt` and pass `--cookies cookies.txt` (or set `paths.ytdlp_cookies`) to avoid YouTube datacenter bot checks.

</details>

## ⚙️ Configuration

All stages, binary/venv paths and tuning parameters live in [`config.yaml`](config.yaml). Most can also be changed from the web UI (**Exports & Settings → Full configuration**).

<details>
<summary><b>Audio & ASR (RFC-001)</b></summary>

- `pipeline.asr_backend`: `"whisper_stable"` or `"whisper_cpp"` (`large-v3-turbo` + Silero VAD)
- `pipeline.enable_demucs`: `true`. Separates `vocals.wav` / `no_vocals.wav` before ASR and stem remixing.
- `pipeline.enable_deepfilternet`: `false`. Keeps consonants clear unless there's heavy mic static.
- `pipeline.enable_diarization`: `false`. Set to `true` and export `HF_TOKEN` for multi-speaker caption colors.
- `audio.initial_prompt`: streamer handles and game jargon (keep ≤ 180 chars to avoid prompt echo).
- `vocab_overrides.json`: deterministic word replacements applied before caption generation.

</details>

<details>
<summary><b>Highlights, framing, captions & audio (RFC-002)</b></summary>

- `highlights`: RMS + speech-burst scoring, pause/word-boundary snapping, padding, overlap suppression, optional dead-air jump cuts.
- `vision`: YuNet/Haar detection, webcam ROI calibration, Rule-of-Thirds framing, optional split ↔ punch-in layout switching, opt-in VLM contact-sheet scoring.
- `assembly.captions`: safe-zone `.ass` captions (`anchor_mode: auto | split_seam | lower_third | center`), orphan balancing, active-word pop.
- `assembly.audio`: two-pass −14 LUFS / −1.5 dBTP, 80 Hz high-pass, voice compression, stem remix (`accompaniment_gain_db: -9.0`).

</details>

<details>
<summary><b>Two-pass ingestion (RFC-003)</b></summary>

- `ingest.mode`: `"auto"` picks heatmap-first, audio-first or single-pass (used for VODs ≤ 600 s and local files).
- `ingest.prefer_heatmap`: `true`. Probes *Most replayed* and downloads only peak windows.
- `ingest.pass1_skip_demucs` / `ingest.retranscribe_sections`: fast pass 1, then per-section Demucs + ASR for exact sync.
- `ingest.fallback_to_single_pass_on_error`: `true`. Falls back to a full download if section pulls are blocked.

</details>

<details>
<summary><b>Discovery, hook banners, publish gate & scoreboard (RFC-004)</b></summary>

- `assembly.captions` / `crop_mode: "blurred_bg"`: 2–3 s `HookTitle` `.ass` opening banner (`Layer=1`) positioned cleanly above the split seam or upper safe-zone, plus blurred-background 9:16 framing (`gblur=sigma=24`) for non-webcam clips.
- **Publish quality gate (`post/publish_checker.py`):** grades clips (`A` / `B` / `skip`) via `min_publish_score`, `tier_a_score`, and `max_dead_air_ratio`, and validates duration, 1080×1920 resolution, loudness bounds, banned phrases, creator credits, and required hashtags into `publish_report.json`.
- **Discovery Radar (`ingest/discovery.py`):** keyless `yt-dlp` lookup (`orchestrator.py discover`) ranking VODs by `views_per_hour` (excluding Shorts) and live streams by concurrent viewers, while flagging URLs already in `archive.txt`.
- **Scoreboard (`post/scoreboard.py`) & Creator Taste (`vision/creator_taste.py`):** local append-only `./data/scoreboard.csv` ledger (`log` / `update` / `report`), paired with `creator_taste.*` closed-loop highlight scoring learned from 24h/72h views, watch retention, and Clip Studio edits.
- **Exports (`integrations.export_formats`, `assembly.nle_export`):** toggle DaVinci Resolve (`.fcpxml`), OpenTimelineIO (`.otio`), Premiere Pro (`_premiere.xml`), Kdenlive (`.kdenlive`), Shotcut (`.mlt`), and `.srt` captions.
- **OmniClips Packs (`packs.*`, `post/packs.py`):** `packs_dir` (`./data/packs`) and `builtin_dir` (`./packs`) for portable `.ocpack.zip`/`.ocpack.json` style/vocab/lexicon/publish-rule bundles.
- **Subtitle translation (`assembly/translator.py`):** opt-in (`enabled: false` by default, `$0`) translation of finalized `.ass` captions and `HookTitle` banners while preserving exact centisecond timestamps and safe-zone layout.

</details>

<details>
<summary><b>LLM & curation modes (RFC-005)</b></summary>

- `llm.provider` / `llm.model` / `llm.fallback_models` / `llm.base_url`: Gemini or any OpenAI-compatible endpoint (Ollama, vLLM).
- `story.*`, `supercut.*`, `thematic.*`: defaults for each curation mode. Word lists live in [`lexicons/`](lexicons).

</details>

## 🔧 Advanced setup

<details>
<summary><b>Isolated ML environments (<code>.venvs/</code>)</b></summary>
<br>

Heavy runtimes get their own environments so `torch` and `numpy` never conflict. They're referenced from `config.yaml`; on Windows, use `Scripts/python.exe` instead of `bin/python`.

```bash
uv venv ./.venvs/demucs --python 3.11
uv pip install --python ./.venvs/demucs/bin/python demucs-infer

uv venv ./.venvs/whisper_stable --python 3.11
uv pip install --python ./.venvs/whisper_stable/bin/python faster-whisper stable-ts-whisperless

uv venv ./.venvs/pyannote --python 3.11          # needs HF_TOKEN
uv pip install --python ./.venvs/pyannote/bin/python pyannote.audio
```

</details>

<details>
<summary><b>Optional binaries (<code>bin/</code>)</b></summary>
<br>

- `deep-filter`: [DeepFilterNet releases](https://github.com/Rikorose/DeepFilterNet/releases)
- `realesrgan-ncnn-vulkan`: [Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan)
- `rife-ncnn-vulkan`, or clone [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) into `vendor/`

> `yt-dlp` is installed from PyPI only and must **not** be cloned into `vendor/`, out of respect for its upstream `.NO_AI` policy.

</details>

## 📁 Project structure

```text
omniclips/
├── orchestrator.py        # CLI + 5-stage pipeline runner (discover, scoreboard, taste, pack)
├── config.yaml            # feature toggles, tuning params, binary & venv paths
├── schemas.py             # Pydantic JobManifest / ClipSpec contracts
├── ingest/                # yt-dlp two-pass fetcher, OBS listener, discovery radar
├── audio/                 # Demucs / DeepFilterNet, Whisper backends, diarization
├── vision/                # highlight scoring, Creator Taste, face tracking & framing
├── assembly/              # slicing, safe-zone captions, loudness, compilations
├── post/                  # upscaling, 60 fps, Resolve / Premiere / OTIO / Kdenlive / Shotcut exporters, OmniClips Packs
├── packs/                 # built-in shareable OmniClips Packs (.ocpack.json)
├── web/bridge.py          # FastAPI bridge for the web UI
├── frontend/              # React + Vite web workstation
├── installer/             # desktop installer build + launcher
├── lexicons/              # keyword-supercut word lists
├── tests/                 # pytest suite
├── docs/                  # README assets (logo, screenshots, demo)
├── bin/  vendor/  .venvs/ # binaries, models & isolated envs (git-ignored)
└── data/                  # raw media, work files & exports (git-ignored)
```

## 🧪 Testing

```bash
uv pip install -e ".[dev]"
pytest
```

## 🗺️ Roadmap

### Shipped
- [x] 5-stage modular architecture with Pydantic contracts
- [x] **RFC-001**: anti-hallucination ASR (Demucs + `large-v3-turbo` + Silero VAD + custom vocabulary)
- [x] **RFC-002**: framing ergonomics, safe-zone captions, −14 LUFS audio, NLE sync
- [x] **RFC-003**: two-pass VOD ingestion (heatmap-first / audio-first + section downloads)
- [x] **RFC-004**: keyless Discovery Radar, hook banners, publish quality gate & performance Scoreboard
- [x] **RFC-005**: four curation modes, lexicons, unified LLM client, native FFmpeg compilations
- [x] Redesigned responsive web workstation (Light & Broadcast Carbon dark mode, live progress, framing previews, watermark/outro WYSIWYG preview, Running Tasks console & in-app Guide)

### Next up
- [x] One-click desktop installer (Windows / macOS) with bundled FFmpeg, `whisper-cli`, and auto-detected GPU runtimes
- [x] DaVinci Resolve & Premiere Pro timeline exports (`.fcpxml` / OpenTimelineIO) alongside Kdenlive and Shotcut
- [x] Closed-loop Scoreboard → highlight scoring ("Creator Taste" weighting learned from 24h/72h views and Clip Studio edits)
- [x] Shareable OmniClips Packs (bundled `.ass` caption styles, `vocab_overrides.json`, supercut lexicons, and publish rules)

## 🙏 Built with

<details>
<summary>The open-source stack behind each stage</summary>
<br>

| Stage | Module | Tools |
| :--- | :--- | :--- |
| Ingest | `ingest/` | [yt-dlp](https://github.com/yt-dlp/yt-dlp), [OBS Studio](https://github.com/obsproject/obs-studio) (`obsws-python`) |
| Audio & ASR | `audio/` | [demucs-infer](https://github.com/openmirlab/demucs-infer), [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), [whisper.cpp](https://github.com/ggml-org/whisper.cpp), [Whisper](https://github.com/openai/whisper) + [stable-ts](https://github.com/jianfch/stable-ts), [pyannote.audio](https://github.com/pyannote/pyannote-audio) |
| Vision & curation | `vision/` | [OpenCV](https://github.com/opencv/opencv) (YuNet / Haar), [Supervision](https://github.com/roboflow/supervision), [Norfair](https://github.com/tryolabs/norfair), inspired by [AI-Youtube-Shorts-Generator](https://github.com/Anil-matcha/AI-Youtube-Shorts-Generator) |
| Assembly | `assembly/` | [FFmpeg](https://ffmpeg.org/), [PyAV](https://github.com/PyAV-Org/PyAV), [pysubs2](https://github.com/tkarabela/pysubs2), [libass](https://github.com/libass/libass), [Editly](https://github.com/mifi/editly) |
| Post & export | `post/`, `web/` | [Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan), [Practical-RIFE](https://github.com/hzwer/Practical-RIFE), [Kdenlive](https://github.com/KDE/kdenlive), [Shotcut](https://github.com/mltframework/shotcut), [FastAPI](https://fastapi.tiangolo.com/) |
| Web UI | `frontend/` | [React](https://react.dev/), [Vite](https://vite.dev/), [Lucide](https://lucide.dev/) |

</details>

## 👤 Author

**Darrent Mathew**: [@BigKloro](https://github.com/BigKloro)

## 📄 License

Copyright © 2026 Darrent Mathew. The OmniClips Studio codebase is released under the [MIT License](LICENSE).

External tools, binaries and pretrained weights (FFmpeg, `yt-dlp`, `whisper.cpp`, `demucs-infer`, DeepFilterNet, `pyannote.audio`, Real-ESRGAN, Practical-RIFE, and others) are distributed separately and remain subject to their own licenses.