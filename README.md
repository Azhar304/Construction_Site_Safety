# Construction Safety AI

Local computer-vision MVP for monitoring construction-site video and flagging personal protective equipment (PPE) violations. The pipeline runs dual YOLO models on uploaded footage, confirms violations across consecutive frames, stores events in SQLite, optionally generates natural-language shift summaries via Ollama, and exposes a Streamlit dashboard for review.

![Dashboard violation summary](docs/screenshots/dashboard-violation-summary.png)

## Features

- **Dual YOLO detection** — site safety model (workers, missing PPE, machinery) plus gear model (helmets, vests, masks, gloves)
- **ByteTrack worker tracking** — violations are tied to track IDs across frames
- **3-frame confirmation** — reduces false positives before an event is recorded
- **Annotated output video** — bounding boxes, violation labels, and a live CCTV-style status bar
- **SQLite event store** — runs, confirmed events, and per-violation frame snapshots
- **AI shift summaries** — Ollama-powered natural-language reports with deterministic fallbacks when offline
- **Streamlit dashboard** — upload footage, run analysis, and review results in one place

## How it works

```text
Video upload  →  YOLO detection + tracking  →  Violation confirmation  →  SQLite + snapshots
                                                      ↓
                                            Annotated output video
                                                      ↓
                                   Ollama shift summary (or fallback text)
                                                      ↓
                                            Streamlit dashboard review
```

1. Each frame is processed by two YOLO models and tracked with ByteTrack.
2. Missing-PPE classes (`No Hardhat`, `No Mask`, `No Safety Vest`) must appear for 3 consecutive frames before confirmation.
3. Confirmed events are saved to SQLite with a cropped snapshot and optional LLM alert text.
4. After the run, a shift summary is generated for the dashboard.

## Screenshots

### Violation detection

The annotator draws color-coded bounding boxes on the output video and saves a snapshot for each confirmed event. Red boxes mark violations; green/cyan boxes mark compliant PPE.

| No Hardhat (HIGH) | No Mask (MEDIUM) | No Safety Vest (HIGH) |
| --- | --- | --- |
| ![No Hardhat violation](docs/screenshots/violation-no-hardhat.jpg) | ![No Mask violation](docs/screenshots/violation-no-mask.jpg) | ![No Safety Vest violation](docs/screenshots/violation-no-safety-vest.jpg) |

Each snapshot includes the on-screen HUD alert (top-left), worker track IDs, and confidence scores from the detector.

### Dashboard — violation log & AI summary

The **Violation summary** tab shows a searchable event table, an AI-generated shift summary, and thumbnail snapshots for quick review.

![Violation summary dashboard](docs/screenshots/dashboard-violation-summary.png)

Example shift summary output:

> Shift review for c1e0af4ad50d45b4856e4eac8f0f3f48.  
> Confirmed events: 108.  
> Severity breakdown: HIGH=74, MEDIUM=34  
> Violation breakdown: Helmet=12, No Hardhat=47, No Mask=22, No Safety Vest=27  
> Recommended actions: review the earliest violations, notify the site lead, and inspect repeat hotspots.

When [Ollama](https://ollama.com) is running with `qwen2.5:3b-instruct`, summaries are written in natural language instead of the template above.

## Requirements

- Python 3.10+
- Input video at `data/videos/site.mp4` (or upload via the dashboard)
- Model weights at `models/construction_site_ppe.pt` and `models/ppe_gear.pt` (auto-downloaded on first run if missing)
- Optional: [Ollama](https://ollama.com) with `qwen2.5:3b-instruct` for LLM summaries and per-event alerts

## Setup

```bash
cd construction-safety-ai
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

Place a sample construction-site video at `data/videos/site.mp4`. Video files are gitignored; use your own clip for testing.

## Run the pipeline (CLI)

From the project root:

```bash
python -m backend.main
```

This reads `data/videos/site.mp4`, writes `data/output/annotated_site.mp4`, and stores run metadata plus confirmed events under `data/runtime/`.

## Run the dashboard

```bash
streamlit run dashboard/app.py
```

1. Upload a construction-site video (MP4, AVI, MOV, MKV, WebM) in the sidebar, or use the default `data/videos/site.mp4`.
2. Click **Run analysis** to process the footage.
3. Review the **Annotated output** tab for the labeled video.
4. Open **Violation summary** for timestamps, violation types, severity, AI shift summary, and event snapshots.

## Run tests

```bash
pytest
```

## Configuration

Key settings live in `backend/core/config.py`:

| Setting | Default | Purpose |
| --- | --- | --- |
| `VIDEO_PATH` | `data/videos/site.mp4` | Input video |
| `OUTPUT_VIDEO_PATH` | `data/output/annotated_site.mp4` | Annotated output |
| `FRAME_SKIP` | `1` | Process every frame (CCTV mode) |
| `CONFIRMATION_FRAMES` | `3` | Frames required before confirming a violation |
| `LLM_ENABLED` | `True` | Attempt Ollama alerts; falls back if unavailable |
| `OLLAMA_MODEL` | `qwen2.5:3b-instruct` | Local LLM model name |

Set `LLM_ENABLED = False` to skip Ollama entirely.

## Violation classes

The site model flags these missing-PPE classes as violations:

| Violation | Severity |
| --- | --- |
| No Hardhat | HIGH |
| No Mask | MEDIUM |
| No Safety Vest | HIGH |

## Project layout

```text
construction-safety-ai/
├── backend/
│   ├── main.py                 # CLI pipeline entry point
│   ├── pipeline.py             # Shared processing logic (CLI + dashboard)
│   ├── core/config.py          # Paths, thresholds, class maps
│   └── services/
│       ├── detector.py         # YOLO detection + ByteTrack
│       ├── annotator.py        # Bounding boxes and HUD overlay
│       ├── violation_tracker.py
│       ├── event_store.py      # SQLite persistence
│       ├── llm_reporter.py     # Ollama alerts + fallbacks
│       └── video_encoder.py    # Browser-playable output encoding
├── dashboard/app.py            # Streamlit UI
├── docs/screenshots/           # README demo images
├── data/
│   ├── videos/site.mp4         # Input (local only)
│   ├── output/                 # Generated annotated video
│   └── runtime/                # SQLite DB + snapshots
├── models/                     # YOLO weights
├── tests/
└── requirements.txt
```

See [Construction-Safety-AI-Overview.md](Construction-Safety-AI-Overview.md) for a fuller status breakdown and remaining work.
