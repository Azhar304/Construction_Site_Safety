from __future__ import annotations

import unittest

from backend.services.llm_reporter import LocalLLMReporter


class LocalLLMReporterTests(unittest.TestCase):
    def test_fallback_alert_and_summary(self):
        reporter = LocalLLMReporter(enabled=False)
        event = {
            "timestamp_sec": 12.0,
            "duration_sec": 3.0,
            "severity": "HIGH",
            "violation_type": "No Hardhat",
        }

        alert = reporter.generate_alert(event)
        summary = reporter.generate_shift_summary([event], run_meta={"run_id": "run-1"})

        self.assertIn("No Hardhat", alert)
        self.assertIn("HIGH", alert)
        self.assertIn("Shift review", summary)
        self.assertIn("No Hardhat", summary)

    def test_prompt_contains_event_payload(self):
        reporter = LocalLLMReporter(enabled=False)
        event = {"severity": "MEDIUM", "violation_type": "No Mask"}

        prompt = reporter._alert_prompt(event)

        self.assertIn("No Mask", prompt)
        self.assertIn("MEDIUM", prompt)


if __name__ == "__main__":
    unittest.main()
