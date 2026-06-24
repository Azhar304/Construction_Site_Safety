import cv2

from backend.core.config import (
    COLOR_COMPLIANT,
    COLOR_DEFAULT,
    COLOR_GEAR,
    COLOR_PERSON,
    COLOR_VIOLATION,
    GEAR_CLASS_NAMES,
    SITE_CLASS_NAMES,
    VIOLATION_CLASS_IDS,
)


def _box_color(class_name: str, class_id: int, source: str) -> tuple:
    if class_id in VIOLATION_CLASS_IDS or class_name.startswith("No "):
        return COLOR_VIOLATION

    if class_name == "Person":
        return COLOR_PERSON

    if source == "gear":
        return COLOR_GEAR

    if class_name in {
        "Hardhat", "Safety Vest", "Mask", "Helmet", "Vest",
        "Gloves", "Goggles", "Safety Shoes",
    }:
        return COLOR_COMPLIANT

    return COLOR_DEFAULT


def draw_detections(frame, detections):
    annotated = frame.copy()
    violations = []

    for det in detections:
        x1, y1, x2, y2 = map(int, det["box"])
        class_name = det["class_name"]
        confidence = det["confidence"]
        is_violation = det["is_violation"]
        track_id = det.get("track_id")

        color = _box_color(class_name, det["class_id"], det["source"])
        thickness = 3 if is_violation else 2

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = class_name
        if track_id is not None:
            label = f"{label} #{track_id}"
        label = f"{label} {confidence:.0%}"

        if is_violation:
            label = f"VIOLATION: {label}"
            violations.append(class_name)

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        text_y = max(y1 - 8, text_h + 8)

        cv2.rectangle(
            annotated,
            (x1, text_y - text_h - 8),
            (x1 + text_w + 8, text_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, text_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    _draw_hud(annotated, violations)

    return annotated, violations


def _draw_hud(frame, violations):
    status = "MONITORING"
    status_color = (0, 200, 0)

    if violations:
        unique = sorted(set(violations))
        status = f"ALERT: {', '.join(unique)}"
        status_color = (0, 0, 255)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (30, 30, 30), -1)
    cv2.putText(
        frame,
        f"CCTV Safety Monitor | {status}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA,
    )


def all_monitored_classes():
    site = list(SITE_CLASS_NAMES.values())
    gear = [name for name in GEAR_CLASS_NAMES.values() if name not in site]
    return site + gear
