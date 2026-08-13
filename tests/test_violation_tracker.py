from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.services.violation_tracker import ViolationTracker


class ViolationTrackerTests(unittest.TestCase):
    def test_confirms_violation_after_consecutive_frames(self):
        tracker = ViolationTracker(confirmation_frames=3)

        detections = [
            {
                "box": [10.0, 10.0, 40.0, 40.0],
                "class_id": 2,
                "class_name": "No Hardhat",
                "confidence": 0.91,
                "is_violation": True,
                "track_id": 7,
                "source": "site",
            }
        ]
        frame = np.zeros((64, 64, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot_dir = Path(tmpdir)
            events = []
            for index in range(3):
                events.extend(
                    tracker.update(
                        run_id="run-1",
                        frame_number=index,
                        timestamp_sec=float(index),
                        frame_image=frame,
                        detections=detections,
                        snapshot_dir=snapshot_dir,
                        frame_period_sec=1.0,
                    )
                )

            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertEqual(event.violation_type, "No Hardhat")
            self.assertEqual(event.severity, "HIGH")
            self.assertTrue(Path(event.snapshot_path).exists())
            self.assertEqual(event.duration_frames, 3)


if __name__ == "__main__":
    unittest.main()
