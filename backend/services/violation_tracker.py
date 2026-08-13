from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2

from backend.core.config import CONFIRMATION_FRAMES, VIOLATION_SEVERITY


@dataclass(frozen=True)
class ViolationSignal:
    violation_type: str
    class_id: int
    track_id: int | None
    confidence: float
    bbox: tuple[float, float, float, float]
    source: str


@dataclass
class ViolationEvent:
    run_id: str
    event_id: str
    violation_type: str
    severity: str
    frame_number: int
    timestamp_sec: float
    first_seen_frame: int
    confirmed_frame: int
    duration_frames: int
    duration_sec: float
    track_id: int | None
    track_key: str
    confidence: float
    bbox: tuple[float, float, float, float]
    source: str
    snapshot_path: str
    alert_text: str = ""
    llm_summary: str = ""
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "event_id": self.event_id,
            "violation_type": self.violation_type,
            "severity": self.severity,
            "frame_number": self.frame_number,
            "timestamp_sec": self.timestamp_sec,
            "first_seen_frame": self.first_seen_frame,
            "confirmed_frame": self.confirmed_frame,
            "duration_frames": self.duration_frames,
            "duration_sec": self.duration_sec,
            "track_id": self.track_id,
            "track_key": self.track_key,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "source": self.source,
            "snapshot_path": self.snapshot_path,
            "alert_text": self.alert_text,
            "llm_summary": self.llm_summary,
            "metadata": self.metadata or {},
        }


@dataclass
class _TrackedSignal:
    signal: ViolationSignal
    count: int
    first_seen_frame: int
    first_seen_sec: float
    last_seen_frame: int
    last_seen_sec: float
    last_bbox: tuple[float, float, float, float]
    confirmed: bool = False


def _bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))

    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def _center_bucket(bbox: tuple[float, float, float, float]) -> tuple[int, int]:
    x1, y1, x2, y2 = bbox
    cx = int(((x1 + x2) / 2) // 64)
    cy = int(((y1 + y2) / 2) // 64)
    return cx, cy


class ViolationTracker:
    def __init__(self, confirmation_frames: int = CONFIRMATION_FRAMES):
        self.confirmation_frames = confirmation_frames
        self._active: dict[str, _TrackedSignal] = {}

    def _signal_key(self, signal: ViolationSignal) -> str:
        if signal.track_id is not None:
            return f"{signal.source}:{signal.violation_type}:track:{signal.track_id}"

        best_key = None
        best_iou = 0.0
        for key, tracked in self._active.items():
            if tracked.signal.track_id is not None:
                continue
            if (
                tracked.signal.violation_type != signal.violation_type
                or tracked.signal.source != signal.source
            ):
                continue
            score = _bbox_iou(tracked.last_bbox, signal.bbox)
            if score > best_iou:
                best_iou = score
                best_key = key

        if best_key and best_iou >= 0.35:
            return best_key

        bucket_x, bucket_y = _center_bucket(signal.bbox)
        return f"{signal.source}:{signal.violation_type}:box:{bucket_x}:{bucket_y}"

    def update(
        self,
        *,
        run_id: str,
        frame_number: int,
        timestamp_sec: float,
        frame_image,
        detections: list[dict[str, Any]],
        snapshot_dir: Path,
        frame_period_sec: float,
    ) -> list[ViolationEvent]:
        signals = [
            ViolationSignal(
                violation_type=det["class_name"],
                class_id=det["class_id"],
                track_id=det.get("track_id"),
                confidence=det["confidence"],
                bbox=tuple(det["box"]),
                source=det["source"],
            )
            for det in detections
            if det.get("is_violation")
        ]

        seen_keys: set[str] = set()
        events: list[ViolationEvent] = []

        for signal in signals:
            key = self._signal_key(signal)
            seen_keys.add(key)

            tracked = self._active.get(key)
            if tracked is None:
                tracked = _TrackedSignal(
                    signal=signal,
                    count=1,
                    first_seen_frame=frame_number,
                    first_seen_sec=timestamp_sec,
                    last_seen_frame=frame_number,
                    last_seen_sec=timestamp_sec,
                    last_bbox=signal.bbox,
                )
                self._active[key] = tracked
            else:
                tracked.signal = signal
                tracked.count += 1
                tracked.last_seen_frame = frame_number
                tracked.last_seen_sec = timestamp_sec
                tracked.last_bbox = signal.bbox

            if tracked.count >= self.confirmation_frames and not tracked.confirmed:
                tracked.confirmed = True
                event = self._build_event(
                    run_id=run_id,
                    key=key,
                    tracked=tracked,
                    frame_number=frame_number,
                    timestamp_sec=timestamp_sec,
                    frame_image=frame_image,
                    snapshot_dir=snapshot_dir,
                    frame_period_sec=frame_period_sec,
                )
                events.append(event)

        for key in list(self._active):
            if key not in seen_keys:
                del self._active[key]

        return events

    def _build_event(
        self,
        *,
        run_id: str,
        key: str,
        tracked: _TrackedSignal,
        frame_number: int,
        timestamp_sec: float,
        frame_image,
        snapshot_dir: Path,
        frame_period_sec: float,
    ) -> ViolationEvent:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        event_id = uuid4().hex
        snapshot_name = (
            f"{frame_number:06d}_{tracked.signal.violation_type.lower().replace(' ', '_')}_{event_id[:8]}.jpg"
        )
        snapshot_path = snapshot_dir / snapshot_name

        if frame_image is not None:
            cv2.imwrite(str(snapshot_path), frame_image)

        duration_frames = tracked.count
        duration_sec = round(duration_frames * frame_period_sec, 2)
        severity = VIOLATION_SEVERITY.get(tracked.signal.violation_type, "MEDIUM")

        return ViolationEvent(
            run_id=run_id,
            event_id=event_id,
            violation_type=tracked.signal.violation_type,
            severity=severity,
            frame_number=frame_number,
            timestamp_sec=round(timestamp_sec, 2),
            first_seen_frame=tracked.first_seen_frame,
            confirmed_frame=frame_number,
            duration_frames=duration_frames,
            duration_sec=duration_sec,
            track_id=tracked.signal.track_id,
            track_key=key,
            confidence=round(tracked.signal.confidence, 4),
            bbox=tracked.signal.bbox,
            source=tracked.signal.source,
            snapshot_path=str(snapshot_path),
            metadata={
                "first_seen_sec": round(tracked.first_seen_sec, 2),
                "last_seen_sec": round(tracked.last_seen_sec, 2),
            },
        )
