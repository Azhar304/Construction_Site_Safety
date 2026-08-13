from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _video_codec(path: Path) -> str | None:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    codec = result.stdout.strip()
    return codec or None


def ensure_browser_playable(video_path: str | Path) -> Path:
    """Re-encode OpenCV MPEG-4 output to H.264 for browser/Streamlit playback."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if not _ffmpeg_available():
        return video_path

    codec = _video_codec(video_path)
    if codec == "h264":
        return video_path

    temp_path = video_path.with_name(f"{video_path.stem}.web{video_path.suffix}")

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(temp_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffmpeg failed to re-encode video")

    temp_path.replace(video_path)
    return video_path
