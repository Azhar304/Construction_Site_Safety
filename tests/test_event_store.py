from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.services.event_store import EventStore
from backend.services.violation_tracker import ViolationEvent


class EventStoreTests(unittest.TestCase):
    def test_persists_runs_and_events(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "events.sqlite3"
            store = EventStore(db_path)

            store.create_run(
                run_id="run-1",
                input_video="input.mp4",
                output_video="output.mp4",
                llm_model="qwen2.5:3b-instruct",
            )

            event = ViolationEvent(
                run_id="run-1",
                event_id="evt-1",
                violation_type="No Mask",
                severity="MEDIUM",
                frame_number=12,
                timestamp_sec=4.0,
                first_seen_frame=10,
                confirmed_frame=12,
                duration_frames=3,
                duration_sec=1.0,
                track_id=2,
                track_key="site:No Mask:track:2",
                confidence=0.84,
                bbox=(1.0, 2.0, 3.0, 4.0),
                source="site",
                snapshot_path="snapshot.jpg",
            )
            store.insert_event(event)
            store.finish_run(
                run_id="run-1",
                total_frames=100,
                total_events=1,
                violation_frames=3,
                summary_text="Summary text",
            )

            runs = store.list_runs()
            events = store.list_events("run-1")

            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "completed")
            self.assertEqual(runs[0]["total_events"], 1)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["violation_type"], "No Mask")
            self.assertEqual(events[0]["bbox"], [1.0, 2.0, 3.0, 4.0])


if __name__ == "__main__":
    unittest.main()
