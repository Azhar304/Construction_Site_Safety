from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.config import (  # noqa: E402
    CONFIDENCE_THRESHOLD,
    FRAME_SKIP,
    GEAR_CLASS_NAMES,
    GEAR_MODEL_PATH,
    OUTPUT_VIDEO_PATH,
    SITE_CLASS_NAMES,
    SITE_MODEL_PATH,
    USE_TRACKING,
    VIDEO_PATH,
    VIOLATION_CLASS_IDS,
)


def _project_path(*parts: str) -> Path:
    return ROOT.joinpath(*parts)


def _file_info(path: Path) -> dict[str, object]:
    exists = path.exists()
    size_mb = round(path.stat().st_size / (1024 * 1024), 2) if exists else 0
    return {
        "path": str(path),
        "exists": exists,
        "size_mb": size_mb,
    }


def _video_bytes(path: Path) -> bytes | None:
    if not path.exists():
        return None

    return path.read_bytes()


def _run_pipeline() -> tuple[bool, str]:
    command = [sys.executable, "-m", "backend.main"]
    env = os.environ.copy()
    env.setdefault("YOLO_CONFIG_DIR", str(ROOT))
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    output = []
    if result.stdout:
        output.append(result.stdout.strip())
    if result.stderr:
        output.append(result.stderr.strip())

    return result.returncode == 0, "\n\n".join(output).strip()


st.set_page_config(
    page_title="Construction Safety AI",
    layout="wide",
)

st.title("Construction Safety AI")
st.caption("Video-based PPE detection dashboard for the current MVP")

left, right = st.columns([1.05, 1.35], gap="large")

with left:
    st.subheader("Pipeline Status")
    video_info = _file_info(_project_path(VIDEO_PATH))
    output_info = _file_info(_project_path(OUTPUT_VIDEO_PATH))
    site_model_info = _file_info(_project_path(SITE_MODEL_PATH))
    gear_model_info = _file_info(_project_path(GEAR_MODEL_PATH))

    metric_cols = st.columns(2)
    metric_cols[0].metric(
        "Input video",
        "Ready" if video_info["exists"] else "Missing",
    )
    metric_cols[1].metric(
        "Output video",
        "Ready" if output_info["exists"] else "Missing",
    )

    metric_cols = st.columns(2)
    metric_cols[0].metric(
        "Site model",
        "Ready" if site_model_info["exists"] else "Missing",
    )
    metric_cols[1].metric(
        "Gear model",
        "Ready" if gear_model_info["exists"] else "Missing",
    )

    metric_cols = st.columns(2)
    metric_cols[0].metric("Frame skip", FRAME_SKIP)
    metric_cols[1].metric("Tracking", "On" if USE_TRACKING else "Off")

    st.divider()
    st.write("Detected site classes")
    st.code(", ".join(SITE_CLASS_NAMES.values()))
    st.write("Detected gear classes")
    st.code(", ".join(GEAR_CLASS_NAMES.values()))
    st.write("Violation classes")
    violation_labels = [
        SITE_CLASS_NAMES[class_id] for class_id in sorted(VIOLATION_CLASS_IDS)
    ]
    st.code(", ".join(violation_labels))

    st.divider()
    if st.button("Run video pipeline", type="primary", use_container_width=True):
        with st.spinner("Running backend.main ..."):
            ok, logs = _run_pipeline()
        st.session_state["last_run_ok"] = ok
        st.session_state["last_run_logs"] = logs
        output_path = _project_path(OUTPUT_VIDEO_PATH)
        st.session_state["last_output_video"] = _video_bytes(output_path)
        st.rerun()

    if "last_run_ok" in st.session_state:
        status_text = "Completed successfully" if st.session_state["last_run_ok"] else "Failed"
        st.metric("Last run", status_text)
        if st.session_state.get("last_run_logs"):
            st.text_area(
                "Run log",
                st.session_state["last_run_logs"],
                height=220,
            )

with right:
    tabs = st.tabs(["Annotated Output", "Input Video", "Configuration"])

    with tabs[0]:
        output_path = _project_path(OUTPUT_VIDEO_PATH)
        output_bytes = st.session_state.get("last_output_video")
        if output_bytes:
            st.video(output_bytes)
        elif output_path.exists():
            st.video(output_path.read_bytes())
        else:
            st.info("No annotated output has been generated yet.")

    with tabs[1]:
        input_path = _project_path(VIDEO_PATH)
        if input_path.exists():
            st.video(str(input_path))
        else:
            st.info("Sample input video is missing.")

    with tabs[2]:
        st.json(
            {
                "video_path": VIDEO_PATH,
                "output_video_path": OUTPUT_VIDEO_PATH,
                "site_model_path": SITE_MODEL_PATH,
                "gear_model_path": GEAR_MODEL_PATH,
                "frame_skip": FRAME_SKIP,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "tracking_enabled": USE_TRACKING,
                "monitored_classes": list(SITE_CLASS_NAMES.values())
                + [
                    name
                    for name in GEAR_CLASS_NAMES.values()
                    if name not in SITE_CLASS_NAMES.values()
                ],
                "project_files": {
                    "input_video": video_info,
                    "output_video": output_info,
                    "site_model": site_model_info,
                    "gear_model": gear_model_info,
                },
            }
        )
