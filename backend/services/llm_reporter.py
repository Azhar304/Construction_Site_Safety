from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections import Counter
from datetime import timedelta
from typing import Any

from backend.core.config import (
    LLM_ENABLED,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
)


class LocalLLMReporter:
    def __init__(
        self,
        *,
        enabled: bool = LLM_ENABLED,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout_seconds: int = OLLAMA_TIMEOUT_SECONDS,
    ):
        self.enabled = enabled
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        if not self.enabled:
            return False

        try:
            request = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(request, timeout=self.timeout_seconds):
                return True
        except Exception:
            return False

    def generate_alert(self, event: dict[str, Any]) -> str:
        prompt = self._alert_prompt(event)
        response = self._generate(prompt)
        if response:
            return response
        return self._fallback_alert(event)

    def generate_shift_summary(
        self,
        events: list[dict[str, Any]],
        *,
        run_meta: dict[str, Any] | None = None,
    ) -> str:
        if not events:
            return (
                "No confirmed PPE violations were recorded in this run."
            )

        prompt = self._summary_prompt(events, run_meta or {})
        response = self._generate(prompt)
        if response:
            return response
        return self._fallback_summary(events, run_meta or {})

    def _generate(self, prompt: str) -> str:
        if not self.enabled:
            return ""

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
            },
        }

        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
            return str(data.get("response", "")).strip()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return ""

    def _alert_prompt(self, event: dict[str, Any]) -> str:
        return (
            "You are a construction site safety assistant. "
            "Write one short alert for a confirmed violation. "
            "Be direct, include severity, violation type, timestamp, and recommended action. "
            "Do not mention that you are an AI.\n\n"
            f"Event: {json.dumps(event, ensure_ascii=True)}"
        )

    def _summary_prompt(
        self,
        events: list[dict[str, Any]],
        run_meta: dict[str, Any],
    ) -> str:
        return (
            "You are a construction site safety assistant. "
            "Summarize the confirmed violations from this shift in a concise review style. "
            "Group by severity and mention the timestamps where violations occurred. "
            "Finish with 2-3 practical recommendations. "
            "Use short paragraphs or bullets.\n\n"
            f"Run metadata: {json.dumps(run_meta, ensure_ascii=True)}\n\n"
            f"Confirmed events: {json.dumps(events, ensure_ascii=True)}"
        )

    def _fallback_alert(self, event: dict[str, Any]) -> str:
        timestamp = self._fmt_seconds(float(event.get("timestamp_sec", 0.0)))
        severity = event.get("severity", "MEDIUM")
        violation = event.get("violation_type", "Violation")
        duration = self._fmt_seconds(float(event.get("duration_sec", 0.0)))
        return (
            f"{severity}: {violation} confirmed at {timestamp} "
            f"for approximately {duration}. Supervisor review recommended."
        )

    def _fallback_summary(
        self,
        events: list[dict[str, Any]],
        run_meta: dict[str, Any],
    ) -> str:
        counts = Counter(event.get("violation_type", "Unknown") for event in events)
        severity_counts = Counter(event.get("severity", "MEDIUM") for event in events)
        total = len(events)
        run_name = run_meta.get("run_id", "current run")

        lines = [
            f"Shift review for {run_name}.",
            f"Confirmed events: {total}.",
            "Severity breakdown: "
            + ", ".join(f"{level}={count}" for level, count in sorted(severity_counts.items())),
            "Violation breakdown: "
            + ", ".join(f"{name}={count}" for name, count in sorted(counts.items())),
            "Recommended actions: review the earliest violations, notify the site lead, and inspect repeat hotspots.",
        ]
        return "\n".join(lines)

    @staticmethod
    def _fmt_seconds(value: float) -> str:
        value = max(0.0, value)
        return str(timedelta(seconds=round(value)))
