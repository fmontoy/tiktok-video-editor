"""Stage 4: Video QA Validator Agent for the TikTok Auto-Editor pipeline.

Provides two verification layers:
- Layer A (Programmatic): FFprobe / FFmpeg checks for file integrity, codecs
  (H.264 + AAC), exact 1080x1920 vertical resolution, 30 fps frame rate,
  duration tolerance, corrupted frames, silent audio (volumedetect), and
  accidental black frames (blackdetect).
- Layer B (Multimodal): Gemini Vision/Video audit using `google-genai`
  Structured Outputs (`MultimodalQAResult`) against the rendered MP4 (or
  sampled keyframes fallback), `timeline.json`, and `transcript.json`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from prompts import load_prompt, render_prompt
from schemas import (
    MultimodalQAResult,
    ProgrammaticQAResult,
    QAIssue,
    QAReport,
    Timeline,
    TranscriptResult,
)

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - allows programmatic QA without google-genai
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Programmatic QA thresholds
FPS_TOLERANCE = 0.5
SILENCE_MEAN_DB_THRESHOLD = -50.0
SILENCE_MAX_DB_THRESHOLD = -35.0
BLACKDETECT_MIN_DURATION = 0.25
BLACKDETECT_PIX_THRESHOLD = 0.10
MAX_BLACK_ISSUES_REPORTED = 10

# Gemini Files API polling defaults
FILE_POLL_INTERVAL_SECONDS = 2.0
FILE_POLL_TIMEOUT_SECONDS = 180.0

# Compiled FFmpeg output parsers
_MEAN_VOLUME_RE = re.compile(
    r"mean_volume:\s*(-?\d+(?:\.\d+)?|-inf)\s*dB", re.IGNORECASE
)
_MAX_VOLUME_RE = re.compile(
    r"max_volume:\s*(-?\d+(?:\.\d+)?|-inf)\s*dB", re.IGNORECASE
)
_BLACKDETECT_RE = re.compile(
    r"black_start:\s*([0-9]+(?:\.[0-9]+)?)\s+black_end:\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)

MULTIMODAL_QA_SYSTEM_PROMPT = load_prompt("validator_system.md")


def _parse_fps(stream: Dict[str, Any]) -> Optional[float]:
    """Parse frame rate from an ffprobe video stream dictionary."""
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = stream.get(key)
        if not raw or raw in ("0/0", "N/A"):
            continue
        raw_str = str(raw).strip()
        try:
            if "/" in raw_str:
                num_str, den_str = raw_str.split("/", 1)
                num = float(num_str)
                den = float(den_str)
                if den > 0 and num > 0:
                    return round(num / den, 3)
            else:
                val = float(raw_str)
                if val > 0:
                    return round(val, 3)
        except (ValueError, ZeroDivisionError):
            continue
    return None


def _parse_db_value(raw: str) -> float:
    """Convert an ffmpeg volumedetect dB token (including '-inf') to a finite float."""
    if raw.lower() == "-inf":
        return -100.0
    return round(float(raw), 2)


def _run_ffprobe(video_path: Path) -> Dict[str, Any]:
    """Execute ffprobe and return parsed JSON metadata for streams and format."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        stderr_msg = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffprobe failed: {stderr_msg}")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("ffprobe output was not a JSON object")
    return data


def _check_corrupted_frames(video_path: Path) -> Tuple[bool, str]:
    """Decode the full stream with ffmpeg to detect corrupted frames or stream errors."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    stderr_text = (proc.stderr or "").strip()
    if proc.returncode != 0 or bool(stderr_text):
        snippet = stderr_text[:400] if stderr_text else f"ffmpeg exited with code {proc.returncode}"
        return True, snippet
    return False, ""


def _check_audio_volume(video_path: Path) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Run ffmpeg volumedetect and return (mean_db, max_db, error_message)."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(video_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    output = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    mean_matches = _MEAN_VOLUME_RE.findall(output)
    max_matches = _MAX_VOLUME_RE.findall(output)

    mean_db = _parse_db_value(mean_matches[-1]) if mean_matches else None
    max_db = _parse_db_value(max_matches[-1]) if max_matches else None

    if proc.returncode != 0 and mean_db is None and max_db is None:
        return None, None, f"ffmpeg volumedetect failed (exit code {proc.returncode})"
    return mean_db, max_db, None


def _check_black_frames(video_path: Path) -> Tuple[List[Tuple[float, float]], Optional[str]]:
    """Run ffmpeg blackdetect and return detected (start, end) intervals in seconds."""
    filter_expr = (
        f"blackdetect=d={BLACKDETECT_MIN_DURATION:.2f}:pix_th={BLACKDETECT_PIX_THRESHOLD:.2f}"
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(video_path),
        "-vf",
        filter_expr,
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    output = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    intervals: List[Tuple[float, float]] = []
    for start_str, end_str in _BLACKDETECT_RE.findall(output):
        try:
            start_val = round(float(start_str), 3)
            end_val = round(float(end_str), 3)
            intervals.append((start_val, end_val))
        except ValueError:
            continue

    if proc.returncode != 0 and not intervals:
        return [], f"ffmpeg blackdetect failed (exit code {proc.returncode})"
    return intervals, None


def run_programmatic_checks(
    video_path: Path,
    expected_duration: float,
    duration_tolerance: float = 0.3,
    expected_width: int = 1080,
    expected_height: int = 1920,
    expected_fps: float = 30.0,
) -> ProgrammaticQAResult:
    """Run Layer A programmatic FFprobe/FFmpeg QA checks on a rendered video.

    Verifies file existence and non-zero size, H.264 video stream, exact
    resolution and FPS, AAC audio stream, duration match within tolerance,
    absence of corrupted frames, non-silent audio via `volumedetect`, and
    absence of accidental black segments via `blackdetect`.

    Args:
        video_path: Path to the rendered MP4 file.
        expected_duration: Expected video duration in seconds (typically voiceover duration).
        duration_tolerance: Maximum allowed absolute duration difference in seconds.
        expected_width: Required video width in pixels (default 1080).
        expected_height: Required video height in pixels (default 1920).
        expected_fps: Required video frame rate (default 30.0, tolerance ±0.5).

    Returns:
        ProgrammaticQAResult with `passed=True` iff zero critical issues were found.
    """
    video_path = Path(video_path)
    issues: List[QAIssue] = []

    logger.info("Running Layer A programmatic QA checks on %s", video_path)

    if not video_path.is_file():
        issues.append(
            QAIssue(
                category="technical",
                severity="critical",
                description=f"Rendered video file does not exist: {video_path}",
                suggested_fix="Verify Stage 3 (editor.render_video) completed and wrote output.mp4.",
            )
        )
        return ProgrammaticQAResult(passed=False, file_exists=False, issues=issues)

    if video_path.stat().st_size <= 0:
        issues.append(
            QAIssue(
                category="technical",
                severity="critical",
                description=f"Rendered video file is empty (0 bytes): {video_path}",
                suggested_fix="Re-render the video and verify ffmpeg/MoviePy finished without truncation.",
            )
        )
        return ProgrammaticQAResult(passed=False, file_exists=True, issues=issues)

    # 1. FFprobe stream & container metadata inspection
    try:
        probe_data = _run_ffprobe(video_path)
    except (FileNotFoundError, subprocess.TimeoutExpired, RuntimeError) as exc:
        logger.error("FFprobe inspection failed for %s: %s", video_path, exc)
        issues.append(
            QAIssue(
                category="technical",
                severity="critical",
                description=f"Failed to probe video metadata with ffprobe: {exc}",
                suggested_fix="Ensure ffprobe is installed and the rendered MP4 container is valid.",
            )
        )
        return ProgrammaticQAResult(passed=False, file_exists=True, issues=issues)

    streams = probe_data.get("streams", [])
    fmt = probe_data.get("format", {})

    video_stream = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"),
        None,
    )
    audio_stream = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"),
        None,
    )

    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    duration: Optional[float] = None
    duration_delta: Optional[float] = None

    # Video stream checks
    if video_stream is None:
        issues.append(
            QAIssue(
                category="technical",
                severity="critical",
                description="No video stream found in rendered MP4.",
                suggested_fix="Ensure MoviePy/ffmpeg exports an H.264 video stream.",
            )
        )
    else:
        raw_vcodec = video_stream.get("codec_name")
        video_codec = str(raw_vcodec).lower() if raw_vcodec else None
        if video_codec != "h264":
            issues.append(
                QAIssue(
                    category="technical",
                    severity="critical",
                    description=f"Unexpected video codec '{video_codec}'; expected 'h264'.",
                    suggested_fix="Encode video with libx264 (`codec='libx264'`).",
                )
            )

        try:
            width = int(video_stream["width"]) if video_stream.get("width") is not None else None
            height = int(video_stream["height"]) if video_stream.get("height") is not None else None
        except (TypeError, ValueError):
            width = None
            height = None

        if width != expected_width or height != expected_height:
            issues.append(
                QAIssue(
                    category="technical",
                    severity="critical",
                    description=(
                        f"Video resolution is {width}x{height}; "
                        f"expected exact {expected_width}x{expected_height}."
                    ),
                    suggested_fix=(
                        f"Resize and center-crop all clips to {expected_width}x{expected_height} "
                        "vertical 9:16 format."
                    ),
                )
            )

        fps = _parse_fps(video_stream)
        if fps is None or abs(fps - expected_fps) > FPS_TOLERANCE:
            issues.append(
                QAIssue(
                    category="technical",
                    severity="critical",
                    description=(
                        f"Video frame rate is {fps} fps; expected {expected_fps} fps "
                        f"(±{FPS_TOLERANCE} fps)."
                    ),
                    suggested_fix=f"Export rendered video at constant {int(round(expected_fps))} fps.",
                )
            )

    # Audio stream checks
    if audio_stream is None:
        issues.append(
            QAIssue(
                category="audio",
                severity="critical",
                description="No audio stream found in rendered MP4.",
                suggested_fix="Mux the voiceover audio track into output.mp4 using AAC codec.",
            )
        )
    else:
        raw_acodec = audio_stream.get("codec_name")
        audio_codec = str(raw_acodec).lower() if raw_acodec else None
        if audio_codec != "aac":
            issues.append(
                QAIssue(
                    category="audio",
                    severity="critical",
                    description=f"Unexpected audio codec '{audio_codec}'; expected 'aac'.",
                    suggested_fix="Encode audio stream with AAC (`audio_codec='aac'`).",
                )
            )

    # Duration check
    raw_duration = fmt.get("duration")
    if raw_duration is None and video_stream is not None:
        raw_duration = video_stream.get("duration")
    if raw_duration is None and audio_stream is not None:
        raw_duration = audio_stream.get("duration")

    if raw_duration is not None:
        try:
            duration = round(float(raw_duration), 3)
        except (TypeError, ValueError):
            duration = None

    if duration is None:
        issues.append(
            QAIssue(
                category="duration",
                severity="critical",
                description="Could not determine final video duration from ffprobe metadata.",
                suggested_fix="Re-render the MP4 with valid container duration metadata.",
            )
        )
    else:
        signed_diff = duration - expected_duration
        duration_delta = round(abs(signed_diff), 3)
        if duration_delta > duration_tolerance:
            direction = "longer" if signed_diff > 0 else "shorter"
            issues.append(
                QAIssue(
                    category="duration",
                    severity="critical",
                    description=(
                        f"Video duration ({duration:.3f}s) is {duration_delta:.3f}s {direction} "
                        f"than expected ({expected_duration:.3f}s), exceeding tolerance "
                        f"±{duration_tolerance:.2f}s."
                    ),
                    suggested_fix=(
                        f"Adjust timeline segment durations so total video duration matches "
                        f"{expected_duration:.2f}s within ±{duration_tolerance:.2f}s."
                    ),
                )
            )

    # 2. Corrupted frame / stream decode check
    corrupted_frames_detected = False
    try:
        corrupted_frames_detected, corrupt_detail = _check_corrupted_frames(video_path)
        if corrupted_frames_detected:
            issues.append(
                QAIssue(
                    category="technical",
                    severity="critical",
                    description=f"FFmpeg reported decode/corruption errors: {corrupt_detail}",
                    suggested_fix=(
                        "Re-render output.mp4 and verify source clips have no corrupted frames "
                        "or invalid seek timestamps."
                    ),
                )
            )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        corrupted_frames_detected = True
        issues.append(
            QAIssue(
                category="technical",
                severity="critical",
                description=f"Failed to run ffmpeg frame-integrity decode check: {exc}",
                suggested_fix="Ensure ffmpeg is installed and the video file is readable.",
            )
        )

    # 3. Audio loudness / silence check (volumedetect)
    audio_mean_db: Optional[float] = None
    audio_max_db: Optional[float] = None
    if audio_stream is not None:
        try:
            audio_mean_db, audio_max_db, vol_err = _check_audio_volume(video_path)
            if vol_err is not None:
                issues.append(
                    QAIssue(
                        category="audio",
                        severity="critical",
                        description=f"Audio volume analysis failed: {vol_err}",
                        suggested_fix="Verify the audio track is valid and readable by ffmpeg.",
                    )
                )
            elif audio_mean_db is None or audio_max_db is None:
                issues.append(
                    QAIssue(
                        category="audio",
                        severity="critical",
                        description="Could not parse mean/max volume from ffmpeg volumedetect output.",
                        suggested_fix="Ensure the rendered video contains an active non-empty audio track.",
                    )
                )
            elif (
                audio_mean_db < SILENCE_MEAN_DB_THRESHOLD
                or audio_max_db < SILENCE_MAX_DB_THRESHOLD
            ):
                issues.append(
                    QAIssue(
                        category="audio",
                        severity="critical",
                        description=(
                            f"Audio track appears silent or near-silent "
                            f"(mean_volume={audio_mean_db:.1f} dB, max_volume={audio_max_db:.1f} dB; "
                            f"thresholds: mean >= {SILENCE_MEAN_DB_THRESHOLD:.1f} dB, "
                            f"max >= {SILENCE_MAX_DB_THRESHOLD:.1f} dB)."
                        ),
                        suggested_fix=(
                            "Verify the voiceover audio track is properly mixed, non-muted "
                            "(`voiceover_volume >= 1.0`), and loudness-normalized to -14 LUFS."
                        ),
                    )
                )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            issues.append(
                QAIssue(
                    category="audio",
                    severity="critical",
                    description=f"Failed to run ffmpeg volumedetect check: {exc}",
                    suggested_fix="Ensure ffmpeg is installed and responsive.",
                )
            )

    # 4. Accidental black frames check (blackdetect)
    black_frame_intervals: List[Tuple[float, float]] = []
    if video_stream is not None:
        try:
            black_frame_intervals, black_err = _check_black_frames(video_path)
            if black_err is not None:
                issues.append(
                    QAIssue(
                        category="black_frames",
                        severity="critical",
                        description=f"Black-frame analysis failed: {black_err}",
                        suggested_fix="Verify ffmpeg blackdetect can decode the video stream.",
                    )
                )
            elif black_frame_intervals:
                for start_s, end_s in black_frame_intervals[:MAX_BLACK_ISSUES_REPORTED]:
                    seg_dur = round(max(0.0, end_s - start_s), 3)
                    issues.append(
                        QAIssue(
                            category="black_frames",
                            severity="critical",
                            timestamp=f"{start_s:.2f}s-{end_s:.2f}s",
                            description=(
                                f"Accidental black frames detected from {start_s:.2f}s to "
                                f"{end_s:.2f}s ({seg_dur:.2f}s duration)."
                            ),
                            suggested_fix=(
                                f"Replace or trim the clip segment covering {start_s:.2f}s-{end_s:.2f}s "
                                "to eliminate black frames or dark transitions."
                            ),
                        )
                    )
                if len(black_frame_intervals) > MAX_BLACK_ISSUES_REPORTED:
                    remaining = len(black_frame_intervals) - MAX_BLACK_ISSUES_REPORTED
                    issues.append(
                        QAIssue(
                            category="black_frames",
                            severity="critical",
                            description=(
                                f"{remaining} additional black-frame intervals were detected "
                                f"(total {len(black_frame_intervals)} intervals)."
                            ),
                            suggested_fix="Inspect source clips and remove black/unexposed frames across the timeline.",
                        )
                    )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            issues.append(
                QAIssue(
                    category="black_frames",
                    severity="critical",
                    description=f"Failed to run ffmpeg blackdetect check: {exc}",
                    suggested_fix="Ensure ffmpeg is installed and responsive.",
                )
            )

    passed = not any(issue.severity == "critical" for issue in issues)
    logger.info(
        "Layer A programmatic QA finished: passed=%s, issues=%d, duration=%s, codec=%s/%s",
        passed,
        len(issues),
        duration,
        video_codec,
        audio_codec,
    )

    return ProgrammaticQAResult(
        passed=passed,
        file_exists=True,
        video_codec=video_codec,
        audio_codec=audio_codec,
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        duration_delta=duration_delta,
        audio_mean_db=audio_mean_db,
        audio_max_db=audio_max_db,
        black_frame_intervals=black_frame_intervals,
        corrupted_frames_detected=corrupted_frames_detected,
        issues=issues,
    )


def _probe_video_duration(video_path: Path) -> Optional[float]:
    """Return video duration in seconds via ffprobe, or None if unavailable."""
    try:
        data = _run_ffprobe(video_path)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not probe duration for %s: %s", video_path, exc)
        return None

    raw = data.get("format", {}).get("duration")
    if raw is None:
        for stream in data.get("streams", []):
            if isinstance(stream, dict) and stream.get("duration") is not None:
                raw = stream["duration"]
                break
    if raw is None:
        return None
    try:
        dur = float(raw)
        return dur if dur > 0 else None
    except (TypeError, ValueError):
        return None


def extract_keyframes(
    video_path: Path,
    output_dir: Path,
    interval_seconds: float = 2.0,
    max_frames: int = 16,
) -> List[Tuple[float, Path]]:
    """Extract timestamped JPEG keyframes from a video using FFmpeg.

    Useful both for lightweight visual inspection and as a fallback when full
    video upload via the Gemini Files API is unavailable.

    Args:
        video_path: Path to the source MP4 file.
        output_dir: Directory where extracted JPEG frames will be written.
        interval_seconds: Desired sampling interval in seconds (must be > 0).
        max_frames: Maximum number of keyframes to extract (must be >= 1).

    Returns:
        Sorted list of `(timestamp_seconds, jpeg_path)` tuples.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if interval_seconds <= 0:
        raise ValueError(f"interval_seconds must be > 0, got {interval_seconds}")
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")

    output_dir.mkdir(parents=True, exist_ok=True)
    duration = _probe_video_duration(video_path)

    extracted: List[Tuple[float, Path]] = []

    if duration is not None and duration > 0:
        # Spread timestamps evenly across the video when interval_seconds would exceed max_frames
        estimated_count = int(duration / interval_seconds) + 1
        if estimated_count > max_frames:
            step = duration / max(max_frames - 1, 1) if max_frames > 1 else duration
        else:
            step = interval_seconds

        timestamps: List[float] = []
        current_ts = 0.0
        max_seek_ts = max(0.0, duration - 0.08)
        while len(timestamps) < max_frames:
            clamped = round(min(current_ts, max_seek_ts), 3)
            if not timestamps or clamped > timestamps[-1] + 1e-3:
                timestamps.append(clamped)
            current_ts += step
            if current_ts >= duration - 1e-3:
                break

        if not timestamps:
            timestamps = [0.0]

        for idx, ts in enumerate(timestamps):
            frame_path = output_dir / f"keyframe_{idx:03d}_{ts:.2f}s.jpg"
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(frame_path),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            if proc.returncode == 0 and frame_path.is_file() and frame_path.stat().st_size > 0:
                extracted.append((ts, frame_path))
            else:
                logger.warning(
                    "Failed to extract keyframe at %.2fs from %s: %s",
                    ts,
                    video_path,
                    (proc.stderr or "").strip(),
                )
    else:
        # Fallback when duration is unavailable: single-pass fps filter
        pattern = output_dir / "keyframe_%04d.jpg"
        fps_expr = f"fps=1/{interval_seconds:.4f}"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            fps_expr,
            "-frames:v",
            str(max_frames),
            "-q:v",
            "3",
            str(pattern),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg keyframe extraction failed: {(proc.stderr or '').strip()}"
            )
        for idx, frame_path in enumerate(sorted(output_dir.glob("keyframe_*.jpg"))):
            if frame_path.stat().st_size > 0:
                extracted.append((round(idx * interval_seconds, 3), frame_path))

    logger.info("Extracted %d keyframes from %s into %s", len(extracted), video_path, output_dir)
    return extracted


def _get_genai_modules() -> Tuple[Any, Any]:
    """Return `(genai, types)` modules, importing lazily if needed."""
    global genai, types  # noqa: PLW0603
    active_genai = genai
    active_types = types

    if active_genai is None:
        try:
            from google import genai as imported_genai

            active_genai = imported_genai
            genai = imported_genai
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required for Layer B multimodal QA. "
                "Install it with `pip install google-genai`."
            ) from exc

    if active_types is None:
        try:
            from google.genai import types as imported_types

            active_types = imported_types
            types = imported_types
        except ImportError:
            active_types = None

    return active_genai, active_types


def _get_file_state_name(file_obj: Any) -> str:
    """Normalize a Gemini Files API file state enum/string into an uppercase name."""
    state = getattr(file_obj, "state", None)
    if state is None:
        return "ACTIVE"
    name = getattr(state, "name", None)
    raw = str(name if name is not None else state).strip().upper()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return raw


def _upload_and_wait_for_video(
    client: Any,
    video_path: Path,
    poll_interval: float = FILE_POLL_INTERVAL_SECONDS,
    poll_timeout: float = FILE_POLL_TIMEOUT_SECONDS,
) -> Any:
    """Upload a video to the Gemini Files API and poll until state is ACTIVE."""
    logger.info("Uploading %s to Gemini Files API...", video_path)
    uploaded = client.files.upload(file=str(video_path))
    file_name = getattr(uploaded, "name", None)

    deadline = time.monotonic() + poll_timeout
    state_name = _get_file_state_name(uploaded)

    while state_name in ("PROCESSING", "STATE_UNSPECIFIED", "PENDING"):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out after {poll_timeout:.0f}s waiting for Gemini file "
                f"{file_name} to become ACTIVE (last state: {state_name})."
            )
        time.sleep(poll_interval)
        if not file_name:
            raise RuntimeError("Uploaded Gemini file has no 'name' attribute for polling.")
        uploaded = client.files.get(name=file_name)
        state_name = _get_file_state_name(uploaded)

    if state_name == "FAILED":
        raise RuntimeError(f"Gemini Files API processing FAILED for {file_name}.")
    if state_name != "ACTIVE":
        raise RuntimeError(
            f"Unexpected Gemini Files API state '{state_name}' for {file_name}."
        )

    logger.info("Gemini uploaded file %s is ACTIVE.", file_name)
    return uploaded


def _build_multimodal_prompt(
    timeline: Timeline,
    transcript: TranscriptResult,
    using_keyframes: bool = False,
) -> str:
    """Render `prompts/validator_user.md` with timeline.json and transcript.json context."""
    media_note = (
        "NOTE: Full video upload was unavailable; you are inspecting timestamped keyframes "
        "sampled across the rendered video."
        if using_keyframes
        else "You are inspecting the full rendered vertical MP4 video."
    )
    return render_prompt(
        "validator_user.md",
        media_note=media_note,
        timeline_json=timeline.model_dump_json(indent=2),
        transcript_json=transcript.model_dump_json(indent=2),
    )


def _parse_multimodal_response(response: Any) -> MultimodalQAResult:
    """Parse a google-genai response into a validated MultimodalQAResult."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, MultimodalQAResult):
        return parsed
    if isinstance(parsed, dict):
        return MultimodalQAResult.model_validate(parsed)

    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Gemini returned an empty multimodal QA response.")

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    return MultimodalQAResult.model_validate_json(cleaned)


def run_multimodal_audit(
    video_path: Path,
    timeline: Timeline,
    transcript: TranscriptResult,
    model: str = "gemini-3.5-flash-lite",
    use_keyframes_fallback: bool = True,
) -> MultimodalQAResult:
    """Run Layer B multimodal visual & editorial QA using Gemini Vision/Video.

    Uploads `video_path` via the Gemini Files API, polls until `ACTIVE`, and
    requests a Structured Output (`MultimodalQAResult`) auditing subtitles,
    semantic alignment with the spoken transcript, and framing/cropping.
    Always cleans up the remote uploaded file. If file upload fails and
    `use_keyframes_fallback=True`, extracts JPEG keyframes and sends them
    inline via `types.Part.from_bytes`.

    Args:
        video_path: Path to the rendered MP4 video.
        timeline: Rendered `Timeline` model (Stage 2 output).
        transcript: Voiceover `TranscriptResult` model (Stage 1 output).
        model: Gemini model name (default `"gemini-2.5-flash"`).
        use_keyframes_fallback: Whether to fall back to JPEG keyframes if video upload fails.

    Returns:
        Validated `MultimodalQAResult(passed, score, issues, fix_instructions)`.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found for multimodal QA: {video_path}")

    active_genai, active_types = _get_genai_modules()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    client = active_genai.Client(api_key=api_key) if api_key else active_genai.Client()

    system_prompt = load_prompt("validator_system.md")

    if active_types is not None and hasattr(active_types, "GenerateContentConfig"):
        config: Any = active_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=MultimodalQAResult,
            temperature=0.2,
        )
    else:
        config = {
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "response_schema": MultimodalQAResult,
            "temperature": 0.2,
        }

    uploaded_file: Any = None
    try:
        try:
            uploaded_file = _upload_and_wait_for_video(client, video_path)
            prompt = _build_multimodal_prompt(timeline, transcript, using_keyframes=False)
            logger.info("Requesting multimodal QA audit from %s (full video)...", model)
            response = client.models.generate_content(
                model=model,
                contents=[uploaded_file, prompt],
                config=config,
            )
            result = _parse_multimodal_response(response)
        except Exception as upload_exc:  # noqa: BLE001
            if not use_keyframes_fallback:
                raise
            logger.warning(
                "Gemini Files API video upload/audit failed (%s); falling back to keyframes.",
                upload_exc,
            )
            with tempfile.TemporaryDirectory(prefix="tiktok_qa_keyframes_") as tmp_dir:
                keyframes = extract_keyframes(video_path, Path(tmp_dir))
                if not keyframes:
                    raise RuntimeError(
                        "Keyframe fallback failed: no keyframes could be extracted."
                    ) from upload_exc

                prompt = _build_multimodal_prompt(timeline, transcript, using_keyframes=True)
                contents: List[Any] = [prompt]
                for ts, frame_path in keyframes:
                    contents.append(f"Keyframe at {ts:.2f}s:")
                    frame_bytes = frame_path.read_bytes()
                    if active_types is not None and hasattr(active_types, "Part"):
                        contents.append(
                            active_types.Part.from_bytes(
                                data=frame_bytes,
                                mime_type="image/jpeg",
                            )
                        )
                    else:
                        contents.append(
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": frame_bytes,
                                }
                            }
                        )

                logger.info(
                    "Requesting multimodal QA audit from %s (%d keyframes fallback)...",
                    model,
                    len(keyframes),
                )
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                result = _parse_multimodal_response(response)
    finally:
        if uploaded_file is not None:
            file_name = getattr(uploaded_file, "name", None)
            if file_name:
                try:
                    client.files.delete(name=file_name)
                    logger.info("Cleaned up Gemini uploaded file %s.", file_name)
                except Exception as del_exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to delete Gemini uploaded file %s: %s", file_name, del_exc
                    )

    # Ensure consistency: any critical issue must fail Layer B
    if result.passed and any(issue.severity == "critical" for issue in result.issues):
        result = result.model_copy(update={"passed": False})

    logger.info(
        "Layer B multimodal QA finished: passed=%s, score=%d, issues=%d",
        result.passed,
        result.score,
        len(result.issues),
    )
    return result


def _compute_overall_score(
    programmatic: ProgrammaticQAResult,
    multimodal: Optional[MultimodalQAResult],
) -> int:
    """Compute overall QA score (0-100) combining Layer A and optional Layer B."""
    if not programmatic.file_exists:
        return 0

    critical_prog = sum(1 for i in programmatic.issues if i.severity == "critical")
    warning_prog = sum(1 for i in programmatic.issues if i.severity == "warning")
    prog_penalty = critical_prog * 25 + warning_prog * 5

    if multimodal is not None:
        raw_score = multimodal.score - prog_penalty
    else:
        raw_score = 100 - prog_penalty

    return max(0, min(100, int(raw_score)))


def _format_issue_line(issue: QAIssue) -> str:
    """Format a single QAIssue into a concise, actionable instruction line."""
    ts_part = f" [{issue.timestamp}]" if issue.timestamp else ""
    fix_part = f" Fix: {issue.suggested_fix}" if issue.suggested_fix else ""
    return f"- ({issue.severity.upper()}/{issue.category}){ts_part} {issue.description}{fix_part}"


def _build_combined_fix_instructions(
    programmatic: ProgrammaticQAResult,
    multimodal: Optional[MultimodalQAResult],
) -> str:
    """Build actionable combined fix instructions for Stage 2 retry."""
    sections: List[str] = []

    prog_actionable = [
        i for i in programmatic.issues if i.severity in ("critical", "warning")
    ]
    if prog_actionable:
        prog_lines = "\n".join(_format_issue_line(i) for i in prog_actionable)
        sections.append(f"Programmatic QA fixes required:\n{prog_lines}")

    if multimodal is not None:
        mm_text = (multimodal.fix_instructions or "").strip()
        if mm_text:
            sections.append(f"Multimodal Visual & Editorial QA fixes required:\n{mm_text}")
        else:
            mm_actionable = [
                i for i in multimodal.issues if i.severity in ("critical", "warning")
            ]
            if mm_actionable:
                mm_lines = "\n".join(_format_issue_line(i) for i in mm_actionable)
                sections.append(f"Multimodal Visual & Editorial QA fixes required:\n{mm_lines}")

    return "\n\n".join(sections).strip()


def validate_video(
    video_path: Path,
    timeline: Timeline,
    transcript: TranscriptResult,
    report_path: Path,
    attempt: int = 1,
    model: str = "gemini-3.5-flash-lite",
    run_multimodal: bool = True,
) -> QAReport:
    """Run full Stage 4 Video QA (Layer A + optional Layer B) and write `qa_report.json`.

    Args:
        video_path: Path to the rendered `output.mp4`.
        timeline: Timeline used to render the video.
        transcript: Voiceover transcript used for semantic/subtitle alignment.
        report_path: Destination path for the human-readable `qa_report.json`.
        attempt: Current pipeline attempt number (1-based).
        model: Gemini model to use for Layer B multimodal audit.
        run_multimodal: If True and video exists, run Layer B Gemini audit.

    Returns:
        Combined `QAReport` saved to `report_path`.
    """
    video_path = Path(video_path)
    report_path = Path(report_path)

    logger.info(
        "Starting Stage 4 Video QA (attempt=%d, run_multimodal=%s) for %s",
        attempt,
        run_multimodal,
        video_path,
    )

    programmatic = run_programmatic_checks(
        video_path=video_path,
        expected_duration=timeline.voiceover_duration,
        duration_tolerance=0.3,
        expected_width=timeline.target_width,
        expected_height=timeline.target_height,
        expected_fps=float(timeline.target_fps),
    )

    multimodal: Optional[MultimodalQAResult] = None
    video_non_empty = (
        programmatic.file_exists
        and video_path.is_file()
        and video_path.stat().st_size > 0
    )

    if run_multimodal and video_non_empty:
        try:
            multimodal = run_multimodal_audit(
                video_path=video_path,
                timeline=timeline,
                transcript=transcript,
                model=model,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Layer B multimodal audit failed unexpectedly: %s", exc)
            multimodal = MultimodalQAResult(
                passed=False,
                score=0,
                issues=[
                    QAIssue(
                        category="technical",
                        severity="critical",
                        description=f"Multimodal QA audit failed: {exc}",
                        suggested_fix=(
                            "Verify GEMINI_API_KEY and network access, or re-run with "
                            "--skip-multimodal-qa."
                        ),
                    )
                ],
                fix_instructions=(
                    f"Multimodal QA audit errored ({exc}); verify Gemini API configuration "
                    "and re-validate."
                ),
            )

    all_issues: List[QAIssue] = list(programmatic.issues)
    if multimodal is not None:
        all_issues.extend(multimodal.issues)

    if run_multimodal:
        passed = programmatic.passed and (multimodal is not None and multimodal.passed)
    else:
        passed = programmatic.passed

    score = _compute_overall_score(programmatic, multimodal)
    fix_instructions = (
        ""
        if passed
        else _build_combined_fix_instructions(programmatic, multimodal)
    )

    report = QAReport(
        passed=passed,
        score=score,
        attempt=attempt,
        programmatic=programmatic,
        multimodal=multimodal,
        issues=all_issues,
        fix_instructions=fix_instructions,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Saved QA report to %s (passed=%s, score=%d, issues=%d)",
        report_path,
        report.passed,
        report.score,
        len(report.issues),
    )

    return report
