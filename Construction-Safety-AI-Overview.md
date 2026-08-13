# Construction Safety AI - Project Overview and Status

Last updated: 2026-06-30

## Project Goal

Construction Safety AI is a computer-vision MVP for monitoring construction-site video and highlighting personal protective equipment (PPE) violations. The current implementation processes a local video file, runs YOLO-based detections, confirms violations across consecutive frames, stores events locally, optionally generates natural-language alerts, and provides a Streamlit dashboard for review.

The original product vision also includes real-time CCTV/RTSP streams, a FastAPI backend, and production deployment. Those parts are not complete yet and are listed in the remaining-work section.

## Current Status Summary

| Area | Status | Notes |
| --- | --- | --- |
| Local video processing | Done | `backend/main.py` reads `data/videos/site.mp4` and writes `data/output/annotated_site.mp4`. |
| OpenCV video utilities | Done | `backend/services/video_processor.py` opens videos and extracts width, height, and FPS. |
| YOLO detection pipeline | Done | `backend/services/detector.py` loads two YOLO models and combines site/gear detections. |
| Detection annotation | Done | `backend/services/annotator.py` draws bounding boxes, labels, and a top status bar. |
| Missing-PPE violation flags | Done | Classes `No Hardhat`, `No Mask`, and `No Safety Vest` are flagged from site model class IDs. |
| Tracking | Done | ByteTrack via Ultralytics `track(..., persist=True)`; track IDs feed the violation tracker. |
| Violation confirmation | Done | `backend/services/violation_tracker.py` requires 3 consecutive frames before confirming an event. |
| Event persistence | Done | `backend/services/event_store.py` stores runs and events in SQLite at `data/runtime/events.sqlite3`. |
| Violation snapshots | Done | Confirmed events save frame crops under `data/runtime/snapshots/<run_id>/`. |
| LLM alert layer | Done | `backend/services/llm_reporter.py` uses Ollama when available; deterministic fallbacks otherwise. |
| Streamlit dashboard | Done | `dashboard/app.py` runs the pipeline, shows output video, timeline, and shift summary. |
| Config | Done | Settings in `backend/core/config.py`; models auto-download if missing. |
| Unit tests | Done | Tests for event store, violation tracker, and LLM reporter fallbacks in `tests/`. |
| Output artifact | Local | Annotated output written to `data/output/annotated_site.mp4` after each run. |
| FastAPI backend | Not done | No API server yet; current entry point is CLI + Streamlit subprocess. |
| Real-time RTSP/webcam | Not done | Pipeline is file-based only. |
| Restricted-zone detection | Not done | No polygon zone configuration or overlap checks. |
| Production deployment | Not done | No Docker, logging framework, or env-based config yet. |

## What Is Implemented

### 1. Video Processing Pipeline

Entry point:

```bash
python -m backend.main
```

The script:

- Loads construction safety detection models (downloads if missing).
- Opens `data/videos/site.mp4`.
- Processes frames using the configured `FRAME_SKIP` (default: every frame).
- Runs detection, annotation, and ByteTrack tracking.
- Confirms violations only after `CONFIRMATION_FRAMES` consecutive detections.
- Saves violation snapshots and inserts confirmed events into SQLite.
- Generates per-event alerts and a shift summary (Ollama or fallback text).
- Writes the annotated result to `data/output/annotated_site.mp4`.

### 2. Detection Pipeline

The detector uses two YOLO models:

- **Site safety model** (`models/construction_site_ppe.pt`) — workers, worn PPE, missing PPE, cones, machinery, vehicles.
- **Gear model** (`models/ppe_gear.pt`) — gloves, vest, goggles, helmet, mask, safety shoes.

Configured site classes:

| ID | Class |
| --- | --- |
| 0 | Hardhat |
| 1 | Mask |
| 2 | No Hardhat |
| 3 | No Mask |
| 4 | No Safety Vest |
| 5 | Person |
| 6 | Safety Cone |
| 7 | Safety Vest |
| 8 | Machinery |
| 9 | Vehicle |

Configured gear classes:

| ID | Class |
| --- | --- |
| 0 | Gloves |
| 1 | Vest |
| 2 | Goggles |
| 3 | Helmet |
| 4 | Mask |
| 5 | Safety Shoes |

Violation class IDs:

```python
VIOLATION_CLASS_IDS = {2, 3, 4}
```

Severity mapping:

| Violation | Severity |
| --- | --- |
| No Hardhat | HIGH |
| No Mask | MEDIUM |
| No Safety Vest | HIGH |

### 3. Violation Tracking and Storage

`ViolationTracker` groups detections by violation type and track ID, counts consecutive frames, and emits a `ViolationEvent` only after confirmation. Each event includes frame number, timestamp, duration, bounding box, snapshot path, and severity.

`EventStore` persists:

- **runs** — input/output paths, frame counts, status, shift summary text
- **events** — confirmed violations linked to a run, with optional LLM alert text

### 4. LLM Reporting

`LocalLLMReporter` connects to Ollama at `http://127.0.0.1:11434` using model `qwen2.5:3b-instruct`. If Ollama is unavailable or `LLM_ENABLED` is `False`, the module uses deterministic template text for alerts and shift summaries.

### 5. Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard shows:

- Pipeline status (input video, models, config)
- Button to run `python -m backend.main`
- Annotated output and input video tabs
- Event timeline with snapshots and shift summary per run
- Current configuration JSON

### 6. Project Structure

```text
construction-safety-ai/
├── backend/
│   ├── main.py
│   ├── core/
│   │   └── config.py
│   └── services/
│       ├── annotator.py
│       ├── detector.py
│       ├── event_store.py
│       ├── llm_reporter.py
│       ├── model_loader.py
│       ├── video_processor.py
│       └── violation_tracker.py
├── dashboard/
│   └── app.py
├── data/
│   ├── videos/site.mp4          # local input (gitignored)
│   ├── output/                  # annotated video (gitignored)
│   └── runtime/                 # SQLite + snapshots (gitignored)
├── models/
│   ├── construction_site_ppe.pt
│   └── ppe_gear.pt
├── tests/
│   ├── test_event_store.py
│   ├── test_llm_reporter.py
│   └── test_violation_tracker.py
├── requirements.txt
├── README.md
└── Construction-Safety-AI-Overview.md
```

## Known Gaps

### High Priority

- **No API server:** Processing is triggered via CLI or Streamlit subprocess, not HTTP endpoints.
- **File input only:** No RTSP, webcam, or live CCTV stream support yet.

### Medium Priority

- **Violation logic is class-based:** The system flags model classes like `No Hardhat` directly. It does not yet associate worn PPE boxes with person boxes using proximity/overlap rules.
- **No restricted-zone detection:** No polygon zone configuration or overlap check.
- **No PDF/export reports:** Summaries are text only (console, SQLite, dashboard).
- **Person-to-PPE association:** Gear model detections are shown but not used to infer violations independently of site-model `No ...` classes.

### Low Priority

- **Environment-based config:** Settings are Python constants, not env vars or a `.env` file.
- **Structured logging:** Output is mostly `print` statements and Streamlit text areas.
- **Performance tuning:** Frame skip, model choice, and batch processing are configurable but not documented for edge deployment.

## Remaining Work Checklist

### Build User-Facing Features

- [ ] Add FastAPI endpoints for processing status, latest violations, and output video metadata.
- [ ] Add upload/input selection for sample videos in the dashboard.
- [ ] Generate exportable daily summary reports (PDF or CSV).

### Improve Safety Logic

- [ ] Associate PPE detections with person boxes instead of relying only on `No ...` classes.
- [ ] Add restricted-zone polygon configuration.
- [ ] Add zone-overlap violation detection.
- [ ] Deduplicate overlapping confirmed events for the same worker and violation type.

### Production Readiness

- [ ] Add RTSP/webcam input support.
- [ ] Add configuration through environment variables or a config file.
- [ ] Add structured logging instead of print-only output.
- [ ] Add error handling for unsupported codecs and partial model failures.
- [ ] Document deployment options for local machine, server, or edge device.

## Recommended Next Step

Add a FastAPI layer that exposes run status, latest events, and annotated video metadata so the dashboard (or external systems) can integrate without spawning a subprocess. After that, consider RTSP input for live-site demos.
