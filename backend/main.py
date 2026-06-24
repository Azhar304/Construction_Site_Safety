import os

import cv2
from tqdm import tqdm

from backend.core.config import (
    FRAME_SKIP,
    OUTPUT_VIDEO_PATH,
    VIDEO_PATH,
)
from backend.services.annotator import all_monitored_classes
from backend.services.detector import Detector
from backend.services.video_processor import VideoProcessor


def main():

    print("Loading construction safety models...")
    print("Monitoring classes:")
    for name in all_monitored_classes():
        print(f"  - {name}")
    print("Violation alerts: No Hardhat, No Mask, No Safety Vest")

    detector = Detector()
    processor = VideoProcessor(VIDEO_PATH)
    cap = processor.open()

    width, height, fps = processor.get_video_info(cap)

    if fps <= 0:
        fps = 30

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_number = 0
    last_labels = []
    last_violations = []
    violation_frames = 0
    cached_frame = None

    print("Processing video (CCTV mode — every frame)...")

    with tqdm(total=total_frames) as pbar:

        while True:
            success, frame = cap.read()

            if not success:
                break

            if frame_number % FRAME_SKIP == 0:
                annotated_frame, last_labels, last_violations = (
                    detector.process_frame(frame)
                )
                cached_frame = annotated_frame

                if last_violations:
                    violation_frames += 1
            else:
                annotated_frame = cached_frame if cached_frame is not None else frame

            writer.write(annotated_frame)

            frame_number += 1
            pbar.update(1)

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print("\nDone!")
    if last_violations:
        print(
            f"Last frame violations: {', '.join(sorted(set(last_violations)))}"
        )
    if last_labels:
        print(f"Last frame detections: {', '.join(last_labels)}")
    print(f"Frames with violations: {violation_frames} / {total_frames}")
    print(f"Output saved to: {OUTPUT_VIDEO_PATH}")


if __name__ == "__main__":
    main()
