from __future__ import annotations

import re
import sys
from collections import Counter
from io import StringIO
from datetime import timedelta
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.config import (  # noqa: E402
    EVENT_DB_PATH,
    GEAR_MODEL_PATH,
    OUTPUT_VIDEO_PATH,
    SITE_MODEL_PATH,
    UPLOAD_DIR,
    VIDEO_PATH,
)
from backend.pipeline import process_video  # noqa: E402
from backend.services.detector import Detector  # noqa: E402
from backend.services.event_store import EventStore  # noqa: E402
from backend.services.llm_reporter import LocalLLMReporter  # noqa: E402
from backend.services.video_encoder import ensure_browser_playable  # noqa: E402

UPLOAD_PATH = ROOT / UPLOAD_DIR
OUTPUT_PATH = ROOT / "data" / "output"
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #f5f7fb; color: #152238; }
        [data-testid="stHeader"] { background: rgba(245, 247, 251, .9); }
        [data-testid="stSidebar"] { background: #101b2d; }
        [data-testid="stSidebar"] * { color: #eef4ff; }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #69d7c0; }
        .hero {
            background: linear-gradient(120deg, #101b2d 0%, #173d58 100%);
            border-radius: 18px; padding: 1.7rem 2rem; margin: .25rem 0 1.25rem;
            color: #fff;
        }
        .hero h1 { margin: 0; font-size: 2rem; letter-spacing: -.035em; }
        .hero p { margin: .45rem 0 0; color: #c6d6e9; }
        .section-label { color: #63748b; font-size: .78rem; font-weight: 700;
            letter-spacing: .08em; text-transform: uppercase; margin-bottom: .2rem; }
        [data-testid="stMetric"] { background: #fff; border: 1px solid #e4eaf2;
            border-radius: 12px; padding: .8rem 1rem; box-shadow: 0 2px 8px rgba(19, 41, 70, .04); }
        [data-testid="stMetricLabel"] { color: #63748b; }
        [data-testid="stMetricValue"] { color: #152238; }
        .run-card { border-left: 4px solid #25a18e; background: #edf9f6; padding: .7rem .9rem;
            border-radius: 0 9px 9px 0; margin: .4rem 0 1rem; color: #174b45; }
        .stTabs [data-baseweb="tab-list"] { gap: 1.5rem; }
        .stTabs [data-baseweb="tab"] { height: 48px; padding: 0; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _project_path(*parts: str) -> Path:
    return ROOT.joinpath(*parts)


def _fmt_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    whole = int(seconds)
    ms = int(round((seconds - whole) * 1000))
    base = str(timedelta(seconds=whole))
    if ms == 1000:
        whole += 1
        ms = 0
        base = str(timedelta(seconds=whole))
    return f"{base}.{ms:03d}"


def _safe_filename(name: str) -> str:
    stem = Path(name).stem
    suffix = Path(name).suffix.lower()
    cleaned = re.sub(r"[^\w.-]+", "_", stem).strip("._") or "upload"
    if suffix not in ALLOWED_EXTENSIONS:
        suffix = ".mp4"
    return f"{cleaned}{suffix}"


def _save_upload(uploaded_file) -> Path:
    UPLOAD_PATH.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_PATH / _safe_filename(uploaded_file.name)
    destination.write_bytes(uploaded_file.getbuffer())
    return destination


def _output_path_for(input_path: Path) -> Path:
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    return OUTPUT_PATH / f"annotated_{input_path.stem}.mp4"


def _resolve_path(path: Path | str | None) -> Path | None:
    if path is None:
        return None
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = ROOT / resolved
    return resolved


def _prepare_video_for_playback(path: Path) -> Path:
    cache_key = f"prepared_video::{path.resolve()}"
    if not st.session_state.get(cache_key):
        with st.spinner("Preparing video for browser playback…"):
            ensure_browser_playable(path)
        st.session_state[cache_key] = True
    return path


def _render_video(
    path: Path | None,
    *,
    empty_message: str,
    prepare: bool = True,
) -> None:
    if path is None or not path.exists():
        st.info(empty_message)
        return

    if prepare:
        try:
            path = _prepare_video_for_playback(path)
        except Exception as exc:
            st.warning(f"Video preview unavailable: {exc}")
            size_mb = round(path.stat().st_size / (1024 * 1024), 1)
            st.caption(f"File saved at `{path}` ({size_mb} MB)")
            return

    st.video(str(path.resolve()))
    size_mb = round(path.stat().st_size / (1024 * 1024), 1)
    try:
        st.caption(f"`{path.relative_to(ROOT)}` · {size_mb} MB")
    except ValueError:
        st.caption(f"`{path}` · {size_mb} MB")

    if size_mb <= 100:
        st.download_button(
            label="Download video",
            data=path.read_bytes(),
            file_name=path.name,
            mime="video/mp4",
            key=f"download-{path.name}-{path.stat().st_mtime_ns}",
        )


def _violation_rows(events: list[dict]) -> list[dict]:
    rows = []
    for index, event in enumerate(events, start=1):
        rows.append(
            {
                "#": index,
                "Timestamp": _fmt_timestamp(event["timestamp_sec"]),
                "Type": event["violation_type"],
                "Severity": event["severity"],
                "Frame": event["frame_number"],
                "Duration": _fmt_timestamp(event["duration_sec"]),
                "Worker ID": (
                    str(event["track_id"])
                    if event.get("track_id") is not None
                    else "N/A"
                ),
                "Confidence": f"{float(event['confidence']):.0%}",
                "Alert": event.get("alert_text") or "",
            }
        )
    return rows


@st.cache_resource
def _load_detector() -> Detector:
    return Detector()


def _run_analysis(input_path: Path, output_path: Path) -> dict | None:
    progress = st.progress(0.0, text="Starting analysis...")
    status = st.empty()

    def on_progress(fraction: float) -> None:
        fraction = min(1.0, max(0.0, fraction))
        if fraction >= 0.92:
            label = "Optimizing video for browser playback…"
        else:
            label = f"Processing frames… {fraction:.0%}"
        progress.progress(fraction, text=label)

    try:
        status.info("Scanning footage for PPE violations.")
        result = process_video(
            input_path,
            output_path,
            detector=_load_detector(),
            progress_callback=on_progress,
        )
        progress.progress(1.0, text="Analysis complete")
        status.success(
            f"Found {result['total_events']} confirmed violation(s) "
            f"across {result['total_frames']} frames."
        )
        return result
    except Exception as exc:
        progress.empty()
        status.error(f"Analysis failed: {exc}")
        return None


def _init_session_state() -> None:
    defaults = {
        "input_path": None,
        "output_path": None,
        "last_result": None,
        "selected_run_id": None,
        "upload_name": None,
        "pending_run": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def main() -> None:
    _init_session_state()

    st.set_page_config(
        page_title="Construction Safety AI",
        page_icon="⛑️",
        layout="wide",
    )

    store = EventStore(_project_path(EVENT_DB_PATH))
    reporter = LocalLLMReporter(enabled=False)

    st.title("Construction Safety AI")
    st.caption("Upload site footage, run PPE violation detection, and review annotated results.")

    with st.sidebar:
        st.header("Upload footage")
        uploaded = st.file_uploader(
            "Construction site video",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            help="Supported formats: MP4, AVI, MOV, MKV, WebM",
        )

        if uploaded is not None:
            saved_path = _save_upload(uploaded)
            st.session_state["input_path"] = saved_path
            st.session_state["output_path"] = _output_path_for(saved_path)
            st.session_state["upload_name"] = uploaded.name
            st.session_state["last_result"] = None

        input_path: Path | None = st.session_state.get("input_path")
        if input_path is None:
            default_input = _project_path(VIDEO_PATH)
            if default_input.exists():
                input_path = default_input
                st.session_state["input_path"] = input_path
                st.session_state["output_path"] = _project_path(OUTPUT_VIDEO_PATH)
                st.session_state["upload_name"] = default_input.name

        if input_path and input_path.exists():
            size_mb = round(input_path.stat().st_size / (1024 * 1024), 2)
            label = st.session_state.get("upload_name") or input_path.name
            st.success(f"Ready: **{label}** ({size_mb} MB)")
        else:
            st.warning("Upload a video or place a sample at `data/videos/site.mp4`.")

        models_ready = (
            _project_path(SITE_MODEL_PATH).exists()
            and _project_path(GEAR_MODEL_PATH).exists()
        )
        st.metric("Models", "Ready" if models_ready else "Missing")

        run_disabled = not input_path or not input_path.exists() or not models_ready
        if st.button(
            "Run analysis",
            type="primary",
            use_container_width=True,
            disabled=run_disabled,
        ):
            st.session_state["pending_run"] = True
            st.rerun()

        with st.expander("Previous runs"):
            runs = store.list_runs()
            if not runs:
                st.caption("No completed runs yet.")
            else:
                for run in runs[:8]:
                    label = (
                        f"{run['started_at'][:19].replace('T', ' ')} · "
                        f"{run.get('total_events', 0)} events"
                    )
                    if st.button(label, key=f"run-{run['run_id']}", use_container_width=True):
                        st.session_state["selected_run_id"] = run["run_id"]
                        st.session_state["last_result"] = None
                        st.session_state["input_path"] = Path(run["input_video"])
                        st.session_state["output_path"] = Path(run["output_video"])
                        st.session_state["upload_name"] = Path(run["input_video"]).name
                        st.rerun()

    if st.session_state.pop("pending_run", False):
        run_input = st.session_state.get("input_path")
        run_output = st.session_state.get("output_path")
        if run_input and run_output:
            result = _run_analysis(Path(run_input), Path(run_output))
            if result:
                st.session_state["last_result"] = result
                st.session_state["selected_run_id"] = result["run_id"]

    result = st.session_state.get("last_result")
    selected_run_id = st.session_state.get("selected_run_id") or store.latest_run_id()

    if result:
        events = result["events"]
        summary_text = result["summary_text"]
        output_path = _resolve_path(result["output_video"])
        input_video = _resolve_path(result["input_video"])
        total_events = result["total_events"]
        total_frames = result["total_frames"]
        violation_frames = result["violation_frames"]
    elif selected_run_id:
        runs = store.list_runs()
        selected_run = next(
            (run for run in runs if run["run_id"] == selected_run_id),
            None,
        )
        if selected_run:
            events = store.list_events(selected_run_id)
            summary_text = selected_run.get("summary_text") or reporter.generate_shift_summary(
                events,
                run_meta=selected_run,
            )
            output_path = _resolve_path(selected_run["output_video"])
            input_video = _resolve_path(selected_run["input_video"])
            total_events = int(selected_run.get("total_events") or 0)
            total_frames = int(selected_run.get("total_frames") or 0)
            violation_frames = int(selected_run.get("violation_frames") or 0)
        else:
            events = []
            summary_text = ""
            output_path = _resolve_path(
                st.session_state.get("output_path") or OUTPUT_VIDEO_PATH
            )
            input_video = _resolve_path(
                st.session_state.get("input_path") or VIDEO_PATH
            )
            total_events = total_frames = violation_frames = 0
    else:
        events = []
        summary_text = ""
        output_path = _resolve_path(
            st.session_state.get("output_path") or OUTPUT_VIDEO_PATH
        )
        input_video = _resolve_path(st.session_state.get("input_path") or VIDEO_PATH)
        total_events = total_frames = violation_frames = 0

    metrics = st.columns(4)
    metrics[0].metric("Confirmed violations", total_events)
    metrics[1].metric("Violation frames", violation_frames)
    metrics[2].metric("Total frames", total_frames)
    metrics[3].metric(
        "Violation rate",
        f"{(violation_frames / total_frames * 100):.1f}%" if total_frames else "—",
    )

    output_tab, summary_tab, source_tab = st.tabs(
        ["Annotated output", "Violation summary", "Source video"]
    )

    with output_tab:
        _render_video(
            output_path,
            empty_message="Run analysis to generate the annotated output video.",
        )

    with summary_tab:
        if not events:
            st.info("No confirmed violations were detected in this run.")
        else:
            st.subheader("Violation log")
            st.dataframe(
                _violation_rows(events),
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Shift summary")
            st.write(summary_text)

            st.subheader("Event snapshots")
            snapshot_cols = st.columns(min(3, len(events)))
            for index, event in enumerate(events[:6]):
                with snapshot_cols[index % len(snapshot_cols)]:
                    snapshot_path = Path(str(event["snapshot_path"]))
                    if snapshot_path.exists():
                        st.image(
                            str(snapshot_path),
                            caption=(
                                f"{event['violation_type']} · "
                                f"{_fmt_timestamp(event['timestamp_sec'])}"
                            ),
                            use_container_width=True,
                        )

            if len(events) > 6:
                st.caption(f"Showing 6 of {len(events)} event snapshots.")

            with st.expander("Inspect raw event data"):
                choice = st.selectbox(
                    "Select event",
                    list(range(len(events))),
                    format_func=lambda idx: (
                        f"{_fmt_timestamp(events[idx]['timestamp_sec'])} · "
                        f"{events[idx]['violation_type']} · "
                        f"{events[idx]['severity']}"
                    ),
                )
                st.json(events[choice])

    with source_tab:
        _render_video(
            input_video,
            empty_message="Upload a video in the sidebar to preview the source footage.",
            prepare=False,
        )


if __name__ == "__main__":
    main()
