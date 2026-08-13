from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2

from backend.core.config import (
    EVENT_DB_PATH,
    FRAME_SKIP,
    OLLAMA_MODEL,
    SNAPSHOT_DIR,
)
from backend.services.detector import Detector
from backend.services.event_store import EventStore
from backend.services.llm_reporter import LocalLLMReporter
from backend.services.video_encoder import ensure_browser_playable
from backend.services.video_processor import VideoProcessor
from backend.services.violation_tracker import ViolationTracker


def process_video(
    video_path: str | Path,
    output_path: str | Path,
    *,
    event_db_path: str | Path | None = None,
    snapshot_root: str | Path | None = None,
    detector: Detector | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Run PPE detection on a video file and persist results."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    event_db_path = Path(event_db_path or EVENT_DB_PATH)
    snapshot_root = Path(snapshot_root or SNAPSHOT_DIR)

    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    root = Path(__file__).resolve().parents[1]
    reporter = LocalLLMReporter()
    reporter.enabled = reporter.is_available()

    if detector is None:
        detector = Detector()

    processor = VideoProcessor(str(video_path))
    cap = processor.open()
    store = EventStore(event_db_path)
    tracker = ViolationTracker()

    run_id = uuid4().hex
    snapshot_dir = root / snapshot_root / run_id

    store.create_run(
        run_id=run_id,
        input_video=str(video_path.resolve()),
        output_video=str(output_path.resolve()),
        llm_model=OLLAMA_MODEL if reporter.enabled else None,
    )

    width, height, fps = processor.get_video_info(cap)
    if fps <= 0:
        fps = 30

    frame_period_sec = FRAME_SKIP / fps
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_number = 0
    violation_frames = 0
    total_events = 0
    cached_frame = None
    all_events: list[dict] = []
    completed = False

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            timestamp_sec = frame_number / fps

            if frame_number % FRAME_SKIP == 0:
                annotated_frame, detections, _, last_violations = detector.process_frame(
                    frame
                )
                cached_frame = annotated_frame

                if last_violations:
                    violation_frames += 1

                events = tracker.update(
                    run_id=run_id,
                    frame_number=frame_number,
                    timestamp_sec=timestamp_sec,
                    frame_image=annotated_frame,
                    detections=detections,
                    snapshot_dir=snapshot_dir,
                    frame_period_sec=frame_period_sec,
                )
                for event in events:
                    event.alert_text = reporter.generate_alert(event.to_dict())
                    store.insert_event(event)
                    all_events.append(event.to_dict())
                    total_events += 1
            else:
                annotated_frame = cached_frame if cached_frame is not None else frame

            writer.write(annotated_frame)
            frame_number += 1

            if progress_callback and total_frames > 0:
                progress_callback(min(0.9, frame_number / total_frames))

        completed = True
    except Exception:
        store.finish_run(
            run_id=run_id,
            total_frames=frame_number,
            total_events=total_events,
            violation_frames=violation_frames,
            summary_text="Processing failed before summary could be generated.",
            status="failed",
        )
        raise
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    if progress_callback:
        progress_callback(0.92)

    ensure_browser_playable(output_path)

    if progress_callback:
        progress_callback(1.0)

    summary = reporter.generate_shift_summary(
        all_events,
        run_meta={
            "run_id": run_id,
            "input_video": str(video_path.resolve()),
            "output_video": str(output_path.resolve()),
            "total_frames": total_frames,
            "violation_frames": violation_frames,
            "event_count": total_events,
        },
    )
    store.finish_run(
        run_id=run_id,
        total_frames=total_frames,
        total_events=total_events,
        violation_frames=violation_frames,
        summary_text=summary,
        status="completed",
    )

    return {
        "run_id": run_id,
        "input_video": str(video_path.resolve()),
        "output_video": str(output_path.resolve()),
        "total_frames": total_frames,
        "total_events": total_events,
        "violation_frames": violation_frames,
        "summary_text": summary,
        "events": all_events,
        "status": "completed" if completed else "failed",
    }
