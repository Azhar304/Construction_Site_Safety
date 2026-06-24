# Construction Safety AI - Project Overview and Status

Last updated: 2026-06-24

## Project Goal

Construction Safety AI is a computer-vision MVP for monitoring construction-site video and highlighting personal protective equipment (PPE) violations. The current implementation processes a local video file, runs YOLO-based detections, draws bounding boxes and alert labels, and writes an annotated output video.

The original product vision also includes real-time CCTV streams, a dashboard, LLM-generated safety reports, persistent alert storage, and daily reporting. Those parts are not complete yet and are listed in the remaining-work section.

## Current Status Summary

| Area | Status | Notes |
| --- | --- | --- |
| Local video processing | Done | `backend/main.py` reads `data/videos/site.mp4` and writes `data/output/annotated_site.mp4`. |
| OpenCV video utilities | Done | `backend/services/video_processor.py` opens videos and extracts width, height, and FPS. |
| YOLO detection pipeline | Mostly done | `backend/services/detector.py` loads two YOLO models and combines site/PPE detections. |
| Detection annotation | Done | `backend/services/annotator.py` draws bounding boxes, labels, and a top status bar. |
| Missing-PPE violation flags | Partial | Classes `No Hardhat`, `No Mask`, and `No Safety Vest` are flagged directly from model class IDs. |
| Tracking | Partial | ByteTrack is enabled through Ultralytics `track(..., persist=True)`, but no higher-level worker history is stored. |
| Output artifact | Done | An annotated sample output already exists at `data/output/annotated_site.mp4`. |
| Config | Partial | Main settings exist in `backend/core/config.py`, but model filenames need cleanup. |
| Tests | Not done | `tests/` exists but contains no test files. |
| FastAPI backend | Not done | No API server exists yet; current `backend/main.py` is a CLI/script entry point. |
| Dashboard | Not done | No Streamlit or React dashboard exists. |
| LLM alert/report layer | Not done | No LangChain, Claude, Ollama, or report-generation code exists. |
| Database/report storage | Not done | No SQLite/PostgreSQL schema or persistence layer exists. |

## What Is Implemented

### 1. Video Processing Script

Entry point:

```bash
python -m backend.main
```

The script:

- Loads construction safety detection models.
- Opens `data/videos/site.mp4`.
- Processes frames using the configured `FRAME_SKIP`.
- Runs detection and annotation.
- Writes the result to `data/output/annotated_site.mp4`.
- Prints final detections, final violations, and total violation-frame count.

Current default configuration processes every frame:

```python
FRAME_SKIP = 1
```

### 2. Detection Pipeline

The detector currently uses two YOLO models:

- Site safety model for workers, PPE, missing PPE, cones, machinery, and vehicles.
- Gear model for gloves, vest, goggles, helmet, mask, and safety shoes.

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

Violation class IDs are currently:

```python
VIOLATION_CLASS_IDS = {2, 3, 4}
```

That means only `No Hardhat`, `No Mask`, and `No Safety Vest` from the site model are treated as violations.

### 3. Annotation and Alert Overlay

The annotation layer:

- Draws colored boxes for all detections.
- Uses red boxes for detected violations.
- Adds `VIOLATION:` to labels for violation classes.
- Shows a top HUD with either `MONITORING` or an alert summary.
- Includes track IDs in labels when the tracking model returns them.

### 4. Existing Data and Artifacts

Current project data:

| Path | Purpose |
| --- | --- |
| `data/videos/site.mp4` | Input sample video. |
| `data/output/annotated_site.mp4` | Generated annotated output video. |
| `models/construction_ppe.pt` | Existing local model file. |
| `yolov8n.pt` | YOLOv8 nano base model file in the project root. |

## Actual Project Structure

```text
construction-safety-ai/
|-- backend/
|   |-- main.py
|   |-- core/
|   |   |-- config.py
|   |-- services/
|       |-- annotator.py
|       |-- detector.py
|       |-- model_loader.py
|       |-- video_processor.py
|-- data/
|   |-- videos/
|   |   |-- site.mp4
|   |-- output/
|       |-- annotated_site.mp4
|-- models/
|   |-- construction_ppe.pt
|-- notebooks/
|-- tests/
|-- requirements.txt
|-- README.md
|-- yolov8n.pt
|-- Construction-Safety-AI-Overview.md
```

## Known Issues and Gaps

### High Priority

- **Model path mismatch:** `models/construction_ppe.pt` exists, but `backend/core/config.py` expects `models/construction_site_ppe.pt` and `models/ppe_gear.pt`. Either rename/update the existing model path or confirm the intended auto-download behavior.
- **No tests:** `tests/` is empty. Add tests for config values, video open failure, detection parsing with mocked YOLO results, and annotation violation output.
- **No API server:** The original overview mentioned FastAPI, but the current project is a script-based pipeline.
- **No dashboard:** There is no Streamlit or React interface yet.

### Medium Priority

- **Violation logic is class-based only:** The system flags model classes like `No Hardhat` directly. It does not yet associate PPE items with specific people using proximity/overlap rules.
- **No 3-frame confirmation logic:** The original design called for confirming violations across consecutive frames. Current code counts frames with violations but does not suppress single-frame false positives.
- **No restricted-zone detection:** There is no polygon zone configuration or overlap check.
- **No persistent alert history:** Violations are not stored in SQLite/PostgreSQL or written to JSON/CSV.
- **No report generation:** Daily summary reports and PDF exports are not implemented.
- **No LLM alert layer:** There is no natural-language report generation yet.

### Low Priority

- **README is empty:** Add setup, run instructions, expected inputs, and screenshots/output notes.
- **Requirements are minimal:** `requirements.txt` includes only `ultralytics`, `opencv-python`, `numpy`, and `tqdm`. Add future dependencies only when the corresponding feature is implemented.
- **Generated/cache files are present:** `__pycache__` and a local `venv/` exist in the workspace. They should stay out of version control when a git repo is used.

## Remaining Work Checklist

### Make the Current MVP Reliable

- [ ] Resolve the model filename/config mismatch.
- [ ] Confirm whether both configured model downloads are required.
- [ ] Add a short README with install and run commands.
- [ ] Add `.gitignore` entries for `venv/`, `__pycache__/`, large generated outputs, and local environment files.
- [ ] Add basic unit tests around video loading, config, detection parsing, and annotation.
- [ ] Add a small smoke-test command that verifies the pipeline can process a short clip.

### Improve Safety Logic

- [ ] Add consecutive-frame confirmation before counting/announcing a violation.
- [ ] Track violation duration per worker or track ID.
- [ ] Associate PPE detections with person boxes instead of relying only on `No ...` classes.
- [ ] Add restricted-zone polygon configuration.
- [ ] Add zone-overlap violation detection.
- [ ] Add severity levels such as `LOW`, `MEDIUM`, `HIGH`, and `CRITICAL`.

### Build User-Facing Features

- [ ] Add FastAPI endpoints for processing status, latest violations, and output video metadata.
- [ ] Add a Streamlit dashboard for local demo use.
- [ ] Show the annotated video and live violation list in the dashboard.
- [ ] Add upload/input selection for sample videos.
- [ ] Store violation events in SQLite for local development.
- [ ] Generate daily summary reports from stored events.

### Add LLM Reporting

- [ ] Define a structured violation-event schema.
- [ ] Batch confirmed violations into a prompt-safe summary.
- [ ] Add an LLM reporter module.
- [ ] Generate human-readable alert text with severity and recommended actions.
- [ ] Keep deterministic violation detection separate from LLM wording.

### Production Readiness

- [ ] Add RTSP/webcam input support.
- [ ] Add configuration through environment variables or a config file.
- [ ] Add logging instead of print-only output.
- [ ] Add error handling for missing videos, failed model downloads, and unsupported codecs.
- [ ] Add performance controls for frame skip, confidence threshold, and model choice.
- [ ] Document deployment options for local machine, server, or edge device.

## Recommended Next Step

Start by fixing the model configuration mismatch and documenting one reliable run command. After that, add tests around the current video-processing MVP before expanding into FastAPI, dashboard, LLM reporting, or database storage.
