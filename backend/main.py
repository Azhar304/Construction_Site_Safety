from __future__ import annotations

import argparse

from backend.core.config import OUTPUT_VIDEO_PATH, VIDEO_PATH
from backend.pipeline import process_video
from backend.services.annotator import all_monitored_classes
from backend.services.llm_reporter import LocalLLMReporter


def main() -> None:
    parser = argparse.ArgumentParser(description="Run construction safety video analysis.")
    parser.add_argument(
        "--video",
        default=VIDEO_PATH,
        help=f"Input video path (default: {VIDEO_PATH})",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_VIDEO_PATH,
        help=f"Annotated output path (default: {OUTPUT_VIDEO_PATH})",
    )
    args = parser.parse_args()

    reporter = LocalLLMReporter()
    reporter.enabled = reporter.is_available()

    print("Loading construction safety models...")
    print("Monitoring classes:")
    for name in all_monitored_classes():
        print(f"  - {name}")
    print("Violation alerts: No Hardhat, No Mask, No Safety Vest")
    print(f"Input: {args.video}")
    print(f"Output: {args.output}")
    print(f"Local LLM available: {reporter.enabled}")
    print("Processing video...")

    result = process_video(args.video, args.output)

    print("\nDone!")
    print(f"Confirmed events: {result['total_events']}")
    print(
        f"Frames with violations: {result['violation_frames']} / {result['total_frames']}"
    )
    print(f"Output saved to: {result['output_video']}")
    print("\nShift summary:")
    print(result["summary_text"])

    for event in result["events"]:
        print(
            f"[EVENT] {event['severity']}: {event['violation_type']} "
            f"at {event['timestamp_sec']:.2f}s -> {event.get('alert_text', '')}"
        )


if __name__ == "__main__":
    main()
