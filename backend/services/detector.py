from ultralytics import YOLO

from backend.core.config import (
    CONFIDENCE_THRESHOLD,
    GEAR_CLASS_NAMES,
    IOU_THRESHOLD,
    SITE_CLASS_NAMES,
    USE_TRACKING,
    VIOLATION_CLASS_IDS,
)
from backend.services.annotator import draw_detections
from backend.services.model_loader import ensure_gear_model, ensure_site_model


class Detector:

    def __init__(self):
        self.site_model = YOLO(ensure_site_model())
        self.gear_model = YOLO(ensure_gear_model())

    def _parse_boxes(self, results, class_names, source):
        detections = []

        if results[0].boxes is None:
            return detections

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            class_name = class_names.get(class_id, str(class_id))
            track_id = None

            if box.id is not None:
                track_id = int(box.id[0])

            detections.append({
                "box": box.xyxy[0].tolist(),
                "class_id": class_id,
                "class_name": class_name,
                "confidence": float(box.conf[0]),
                "is_violation": class_id in VIOLATION_CLASS_IDS,
                "track_id": track_id,
                "source": source,
            })

        return detections

    def process_frame(self, frame):
        predict_kwargs = {
            "conf": CONFIDENCE_THRESHOLD,
            "iou": IOU_THRESHOLD,
            "verbose": False,
        }

        if USE_TRACKING:
            site_results = self.site_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                **predict_kwargs,
            )
        else:
            site_results = self.site_model(frame, **predict_kwargs)

        gear_results = self.gear_model(frame, **predict_kwargs)

        detections = []
        detections.extend(
            self._parse_boxes(site_results, SITE_CLASS_NAMES, "site")
        )
        detections.extend(
            self._parse_boxes(gear_results, GEAR_CLASS_NAMES, "gear")
        )

        annotated_frame, violations = draw_detections(frame, detections)

        labels = sorted({d["class_name"] for d in detections})

        return annotated_frame, detections, labels, violations
