"""Stage 2: Director Agent for TikTok auto-editing pipeline.

Probes raw video clips with ``ffprobe``, constructs editorial prompts enforcing
short-form pacing/audio/duration rules, calls Gemini Structured Outputs via the
``google-genai`` SDK to generate an editing ``Timeline``, and runs deterministic
post-LLM validation and duration normalization before saving ``timeline.json``.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - allows importing/testing without google-genai
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

from prompts import load_prompt, render_prompt
from schemas import ClipMetadata, ClipSegment, Timeline, TranscriptResult

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_DURATION_TOLERANCE = 0.2
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov"}
EXCLUDED_OUTPUT_PATTERNS = ("output.mp4", "output_*.mp4", "temp_*.mp4")
MIN_SEGMENT_SPAN = 0.05


def _parse_frame_rate(rate_str: Optional[str]) -> Optional[float]:
    """Safely parse an ffprobe fractional or decimal frame-rate string."""
    if not rate_str or not isinstance(rate_str, str):
        return None
    cleaned = rate_str.strip()
    if not cleaned:
        return None
    try:
        if "/" in cleaned:
            num_str, den_str = cleaned.split("/", 1)
            numerator = float(num_str)
            denominator = float(den_str)
            if denominator == 0.0:
                return None
            fps = numerator / denominator
        else:
            fps = float(cleaned)
    except (ValueError, ZeroDivisionError):
        return None

    if not math.isfinite(fps) or fps <= 0.0:
        return None
    return fps


def _extract_fps(video_stream: Dict[str, Any]) -> float:
    """Extract a sensible FPS value from an ffprobe video stream dictionary."""
    candidates = [
        _parse_frame_rate(video_stream.get("avg_frame_rate")),
        _parse_frame_rate(video_stream.get("r_frame_rate")),
    ]
    # Prefer a realistic frame rate in (0, 240] to avoid container timebase artifacts (e.g. 90000/1).
    for fps in candidates:
        if fps is not None and 0.0 < fps <= 240.0:
            return round(fps, 3)
    for fps in candidates:
        if fps is not None:
            return round(fps, 3)
    logger.warning("Could not parse valid FPS from video stream; defaulting to 30.0.")
    return 30.0


def _extract_rotation(video_stream: Dict[str, Any]) -> int:
    """Extract display rotation angle in degrees from stream tags or side data."""
    tags = video_stream.get("tags") or {}
    rotate_tag = tags.get("rotate")
    if rotate_tag is not None:
        try:
            return int(float(rotate_tag))
        except (TypeError, ValueError):
            pass

    for side_data in video_stream.get("side_data_list") or []:
        if isinstance(side_data, dict) and "rotation" in side_data:
            try:
                return int(float(side_data["rotation"]))
            except (TypeError, ValueError):
                pass
    return 0


def _parse_hhmmss_duration(raw: str) -> Optional[float]:
    """Parse an HH:MM:SS.mmm duration tag into seconds."""
    match = re.match(r"^\s*(\d+):(\d+):(\d+(?:\.\d+)?)\s*$", raw)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    total = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return total if math.isfinite(total) and total > 0.0 else None


def _extract_duration(probe_data: Dict[str, Any], video_stream: Dict[str, Any]) -> Optional[float]:
    """Extract positive clip duration in seconds from ffprobe JSON output."""
    format_info = probe_data.get("format") or {}
    for candidate in (format_info.get("duration"), video_stream.get("duration")):
        if candidate is None:
            continue
        try:
            value = float(candidate)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0.0:
            return value

    for tags in (video_stream.get("tags") or {}, format_info.get("tags") or {}):
        for key in ("DURATION", "duration"):
            if key in tags and isinstance(tags[key], str):
                parsed = _parse_hhmmss_duration(tags[key])
                if parsed is not None:
                    return parsed
    return None


def probe_video_clip(clip_path: Path, description: Optional[str] = None) -> ClipMetadata:
    """Probe a video file using ``ffprobe`` and return structured ``ClipMetadata``.

    Args:
        clip_path: Path to the video file to inspect.
        description: Optional human-readable description or semantic hint.

    Returns:
        Populated :class:`ClipMetadata` with exact duration, dimensions, FPS,
        audio stream presence, and description.

    Raises:
        RuntimeError: If the file does not exist, ``ffprobe`` fails or is
            missing, output cannot be parsed, or the file has no valid video
            stream or duration.
    """
    path = Path(clip_path)
    if not path.is_file():
        raise RuntimeError(f"Video clip file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffprobe executable not found in PATH. Please install FFmpeg."
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to execute ffprobe for {path}: {exc}") from exc

    if result.returncode != 0:
        stderr_msg = result.stderr.strip() or "no stderr output"
        raise RuntimeError(
            f"ffprobe failed for '{path}' (exit code {result.returncode}): {stderr_msg}"
        )

    try:
        probe_data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Failed to parse ffprobe JSON output for '{path}': {exc}"
        ) from exc

    streams = probe_data.get("streams") or []
    video_stream = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        raise RuntimeError(f"No video stream found in '{path}'.")

    has_audio = any(
        isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams
    )

    try:
        width = int(video_stream["width"])
        height = int(video_stream["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Missing or invalid video dimensions in ffprobe output for '{path}'."
        ) from exc

    rotation = _extract_rotation(video_stream)
    if abs(rotation) % 180 == 90:
        width, height = height, width

    duration = _extract_duration(probe_data, video_stream)
    if duration is None or duration <= 0.0:
        raise RuntimeError(f"Could not determine a valid positive duration for '{path}'.")

    fps = _extract_fps(video_stream)

    metadata = ClipMetadata(
        filename=path.name,
        filepath=str(path.resolve()),
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        has_audio=has_audio,
        description=description,
    )
    logger.debug(
        "Probed clip '%s': duration=%.3fs, %dx%d @ %.3ffps, has_audio=%s",
        metadata.filename,
        metadata.duration,
        metadata.width,
        metadata.height,
        metadata.fps,
        metadata.has_audio,
    )
    return metadata


def _is_excluded_output(filename: str) -> bool:
    """Return True if filename matches a rendered/temporary output pattern."""
    lowered = filename.lower()
    return any(fnmatch.fnmatch(lowered, pattern) for pattern in EXCLUDED_OUTPUT_PATTERNS)


def _load_clip_descriptions(day_dir: Path) -> Dict[str, str]:
    """Load optional filename -> description map from clips.json / descriptions.json."""
    descriptions: Dict[str, str] = {}
    # Load descriptions.json first so clips.json overrides it if both exist.
    for candidate_name in ("descriptions.json", "clips.json"):
        desc_path = day_dir / candidate_name
        if not desc_path.is_file():
            continue
        try:
            raw_data = json.loads(desc_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not load clip descriptions from '%s': %s", desc_path, exc)
            continue

        if not isinstance(raw_data, dict):
            logger.warning(
                "Expected a JSON object mapping filename -> description in '%s'; ignoring.",
                desc_path,
            )
            continue

        for key, value in raw_data.items():
            if not isinstance(key, str):
                continue
            if isinstance(value, str) and value.strip():
                descriptions[key.strip()] = value.strip()
            elif isinstance(value, dict):
                nested_desc = value.get("description")
                if isinstance(nested_desc, str) and nested_desc.strip():
                    descriptions[key.strip()] = nested_desc.strip()

    return descriptions


def _derive_hint_from_stem(clip_path: Path) -> str:
    """Derive a clean semantic hint from a clip's filename stem."""
    hint = re.sub(r"[_\-]+", " ", clip_path.stem).strip()
    hint = re.sub(r"\s+", " ", hint)
    return hint or clip_path.stem


def _lookup_description(clip_path: Path, descriptions: Dict[str, str]) -> str:
    """Look up a human description for clip_path, falling back to a stem hint."""
    if clip_path.name in descriptions:
        return descriptions[clip_path.name]

    lower_map = {k.lower(): v for k, v in descriptions.items()}
    if clip_path.name.lower() in lower_map:
        return lower_map[clip_path.name.lower()]
    if clip_path.stem.lower() in lower_map:
        return lower_map[clip_path.stem.lower()]

    return _derive_hint_from_stem(clip_path)


def discover_clips(day_dir: Path) -> List[ClipMetadata]:
    """Scan ``day_dir`` for source video clips and probe each with ``ffprobe``.

    Includes ``.mp4``, ``.MP4``, ``.mov``, and ``.MOV`` files while excluding
    rendered outputs (``output.mp4``, ``output_*.mp4``, ``temp_*.mp4``) and
    hidden dotfiles. Loads optional human descriptions from
    ``day_dir / "clips.json"`` or ``day_dir / "descriptions.json"``, otherwise
    derives a semantic hint from the filename stem.

    Args:
        day_dir: Directory containing the daily raw clips and voiceover.

    Returns:
        Sorted list of :class:`ClipMetadata` objects.

    Raises:
        FileNotFoundError: If ``day_dir`` does not exist or is not a directory.
    """
    directory = Path(day_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Day directory not found: {directory}")

    descriptions = _load_clip_descriptions(directory)

    clip_paths: List[Path] = []
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        if entry.name.startswith("."):
            continue
        if entry.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            continue
        if _is_excluded_output(entry.name):
            logger.debug("Skipping rendered/temporary video file: %s", entry.name)
            continue
        clip_paths.append(entry)

    clip_paths.sort(key=lambda p: (p.name.lower(), p.name))

    discovered: List[ClipMetadata] = []
    for clip_path in clip_paths:
        desc = _lookup_description(clip_path, descriptions)
        discovered.append(probe_video_clip(clip_path, description=desc))

    logger.info("Discovered %d source video clip(s) in '%s'.", len(discovered), directory)
    return discovered


def build_system_prompt() -> str:
    """Load the Director Agent editorial system prompt from `prompts/director_system.md`."""
    return load_prompt("director_system.md")


def build_user_prompt(
    transcript: TranscriptResult,
    clips: List[ClipMetadata],
    fix_instructions: Optional[str] = None,
    previous_timeline: Optional[Timeline] = None,
) -> str:
    """Render `prompts/director_user.md` with transcript, clip catalog, and QA feedback.

    Args:
        transcript: Structured voiceover transcription with timestamps and silence gaps.
        clips: Probed video clip metadata available for editing.
        fix_instructions: Optional QA Validator feedback from a failed attempt.
        previous_timeline: Optional previous ``Timeline`` to repair during QA retries.

    Returns:
        Formatted prompt string for Gemini.
    """
    voiceover_filename = Path(transcript.audio_file).name
    min_total = max(0.0, transcript.duration - DEFAULT_DURATION_TOLERANCE)
    max_total = transcript.duration + DEFAULT_DURATION_TOLERANCE
    min_recommended_cuts = max(2, int(round(transcript.duration / 4.2)))
    max_recommended_cuts = max(min_recommended_cuts + 2, int(round(transcript.duration / 2.2)))

    if transcript.segments:
        transcript_segments = "\n".join(
            f"- [{seg.start:.2f}s -> {seg.end:.2f}s] {seg.text.strip()}"
            for seg in transcript.segments
        )
    else:
        transcript_segments = "- (no segment breakdown provided)"

    if transcript.silence_gaps:
        silence_gaps = "\n".join(
            f"- [{gap.start:.2f}s -> {gap.end:.2f}s] duration={gap.duration:.2f}s"
            for gap in transcript.silence_gaps
        )
    else:
        silence_gaps = "- None"

    available_clips = "\n".join(
        f"- filename: {clip.filename} | duration: {clip.duration:.3f}s "
        f"(valid range [0.0, {clip.duration:.3f}]) | "
        f"resolution: {clip.width}x{clip.height} | fps: {clip.fps:.2f} | "
        f"has_audio: {clip.has_audio} | "
        f"description: {clip.description or _derive_hint_from_stem(Path(clip.filename))}"
        for clip in clips
    )

    qa_feedback_section = ""
    if fix_instructions or previous_timeline is not None:
        qa_lines: List[str] = [
            "",
            "",
            "## QA VALIDATOR FEEDBACK (RETRY — MUST FIX)",
            "The previous edit failed quality validation. You MUST fix every issue "
            "described below while keeping all duration bounds and editorial rules intact.",
        ]
        if fix_instructions:
            qa_lines.extend(["", "### Validator Fix Instructions", fix_instructions.strip()])
        if previous_timeline is not None:
            qa_lines.extend(
                [
                    "",
                    "### Previous Timeline JSON",
                    "```json",
                    previous_timeline.model_dump_json(indent=2),
                    "```",
                ]
            )
        qa_feedback_section = "\n".join(qa_lines)

    return render_prompt(
        "director_user.md",
        voiceover_filename=voiceover_filename,
        language=transcript.language,
        voiceover_duration=f"{transcript.duration:.3f}",
        min_total=f"{min_total:.3f}",
        max_total=f"{max_total:.3f}",
        min_recommended_cuts=str(min_recommended_cuts),
        max_recommended_cuts=str(max_recommended_cuts),
        full_text=transcript.full_text.strip() or "(empty transcript)",
        transcript_segments=transcript_segments,
        silence_gaps=silence_gaps,
        available_clips=available_clips,
        qa_feedback_section=qa_feedback_section,
    )


def _resolve_clip(clip_filename: str, clips: Sequence[ClipMetadata]) -> ClipMetadata:
    """Resolve a segment's clip_filename to a known ClipMetadata (case-insensitively)."""
    exact_map = {clip.filename: clip for clip in clips}
    if clip_filename in exact_map:
        return exact_map[clip_filename]

    lower_map = {clip.filename.lower(): clip for clip in clips}
    lowered = clip_filename.strip().lower()
    if lowered in lower_map:
        return lower_map[lowered]

    basename_lower = Path(clip_filename.strip()).name.lower()
    if basename_lower in lower_map:
        return lower_map[basename_lower]

    available = ", ".join(clip.filename for clip in clips)
    raise ValueError(
        f"Timeline references unknown clip '{clip_filename}'. "
        f"Available clips: [{available}]"
    )


def _clamp_segment(segment: ClipSegment, clip: ClipMetadata) -> ClipSegment:
    """Clamp a ClipSegment strictly within [0.0, clip.duration] with end > start."""
    max_dur = clip.duration
    if max_dur <= 0.0:
        raise ValueError(f"Clip '{clip.filename}' has non-positive duration {max_dur}.")

    min_span = min(MIN_SEGMENT_SPAN, max_dur)
    orig_span = max(segment.end - segment.start, min_span)

    start = max(0.0, min(float(segment.start), max_dur))
    end = max(0.0, min(float(segment.end), max_dur))

    if end <= start:
        if segment.start >= max_dur:
            end = max_dur
            start = max(0.0, end - min(orig_span, max_dur))
        else:
            end = min(max_dur, start + min_span)
            if end <= start:
                end = max_dur
                start = max(0.0, max_dur - min_span)

    # Round carefully without ever exceeding max_dur or collapsing end <= start.
    start_r = max(0.0, round(start, 4))
    end_r = min(max_dur, round(end, 4))
    if end_r <= start_r:
        end_r = min(max_dur, round(start_r + min_span, 4))
        if end_r <= start_r:
            start_r = max(0.0, round(max_dur - min_span, 4))
            end_r = max_dur

    speed = max(0.25, min(4.0, float(segment.speed)))
    ambient_volume = max(0.0, min(1.0, float(segment.ambient_volume)))

    return ClipSegment(
        clip_filename=clip.filename,
        start=start_r,
        end=end_r,
        speed=speed,
        ambient_volume=ambient_volume,
        reason=segment.reason,
    )


def _pick_extension_clip(
    clips: Sequence[ClipMetadata], last_clip_filename: Optional[str]
) -> ClipMetadata:
    """Choose a valid clip to append when extending a short timeline."""
    candidates = [c for c in clips if c.filename != last_clip_filename]
    pool = candidates if candidates else list(clips)
    # Prefer the longest available clip so we minimize extra fragmented cuts.
    return max(pool, key=lambda c: c.duration)


def validate_and_normalize_timeline(
    timeline: Timeline,
    clips: List[ClipMetadata],
    target_duration: float,
    tolerance: float = DEFAULT_DURATION_TOLERANCE,
) -> Timeline:
    """Deterministically validate and normalize an LLM-generated ``Timeline``.

    Guarantees:
    - Every ``clip_filename`` exists in ``clips`` (case-insensitive resolution;
      raises ``ValueError`` if unknown).
    - Every segment's ``start`` and ``end`` are strictly clamped within
      ``[0.0, clip.duration]`` with ``end > start``.
    - ``voiceover_volume`` is enforced to ``1.0``.
    - Total summed ``output_duration`` lands strictly within
      ``target_duration ± tolerance`` by trimming or extending/appending valid
      segments within clip bounds.

    Args:
        timeline: Candidate ``Timeline`` returned by the LLM.
        clips: Available probed video clips.
        target_duration: Expected voiceover duration in seconds.
        tolerance: Allowed absolute deviation from ``target_duration`` (default ``0.2``).

    Returns:
        A validated, normalized :class:`Timeline`.

    Raises:
        ValueError: If inputs are invalid or a segment references an unknown clip.
    """
    if not clips:
        raise ValueError("Cannot validate timeline: clips list is empty.")
    if target_duration <= 0.0 or not math.isfinite(target_duration):
        raise ValueError(f"target_duration must be a positive finite number, got {target_duration}.")
    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise ValueError(f"tolerance must be a non-negative finite number, got {tolerance}.")
    if not timeline.segments:
        raise ValueError("Timeline must contain at least one ClipSegment.")

    clip_by_name: Dict[str, ClipMetadata] = {clip.filename: clip for clip in clips}
    normalized_segments: List[ClipSegment] = []

    for seg in timeline.segments:
        clip = _resolve_clip(seg.clip_filename, clips)
        clamped = _clamp_segment(seg, clip)
        normalized_segments.append(clamped)

    total_duration = sum(seg.output_duration for seg in normalized_segments)
    delta = target_duration - total_duration

    if abs(delta) > tolerance:
        logger.info(
            "Timeline total duration %.3fs differs from target %.3fs by %+.3fs "
            "(tolerance ±%.3fs); normalizing deterministically.",
            total_duration,
            target_duration,
            -delta,
            tolerance,
        )

    # Case 1: Timeline is too long -> trim from the end (dropping trailing segments if needed).
    if total_duration > target_duration + tolerance:
        excess = total_duration - target_duration
        while excess > 1e-6 and normalized_segments:
            last = normalized_segments[-1]
            clip = clip_by_name[last.clip_filename]
            seg_out = last.output_duration

            min_remaining_out = (
                min(MIN_SEGMENT_SPAN, clip.duration) / last.speed
                if len(normalized_segments) == 1
                else 0.1
            )

            if seg_out - excess >= min_remaining_out:
                new_end = last.end - excess * last.speed
                new_end = max(last.start + 1e-3, min(clip.duration, round(new_end, 4)))
                if new_end <= last.start:
                    new_end = min(clip.duration, last.start + 1e-3)
                normalized_segments[-1] = ClipSegment(
                    clip_filename=last.clip_filename,
                    start=last.start,
                    end=new_end,
                    speed=last.speed,
                    ambient_volume=last.ambient_volume,
                    reason=last.reason,
                )
                excess = 0.0
                break

            if len(normalized_segments) > 1:
                normalized_segments.pop()
                excess -= seg_out
            else:
                # Single segment must match a very short target_duration.
                needed_src = max(1e-3, target_duration * last.speed)
                if last.start + needed_src <= clip.duration:
                    new_start = last.start
                    new_end = min(clip.duration, round(last.start + needed_src, 4))
                else:
                    new_start = 0.0
                    new_end = min(clip.duration, round(needed_src, 4))
                if new_end <= new_start:
                    new_start = 0.0
                    new_end = min(clip.duration, max(1e-3, needed_src))
                normalized_segments[0] = ClipSegment(
                    clip_filename=last.clip_filename,
                    start=new_start,
                    end=new_end,
                    speed=last.speed,
                    ambient_volume=last.ambient_volume,
                    reason=last.reason,
                )
                excess = 0.0
                break

    # Case 2: Timeline is too short -> extend final segment within clip bounds, then append.
    total_duration = sum(seg.output_duration for seg in normalized_segments)
    if total_duration < target_duration - tolerance:
        shortfall = target_duration - total_duration

        # Step 2a: Extend the final segment forward up to clip.duration, then backward to 0.0.
        last = normalized_segments[-1]
        clip = clip_by_name[last.clip_filename]
        new_start = last.start
        new_end = last.end

        forward_room = clip.duration - new_end
        if forward_room > 1e-6 and shortfall > 1e-6:
            add_fwd = min(forward_room, shortfall * last.speed)
            new_end = min(clip.duration, round(new_end + add_fwd, 4))
            shortfall = max(0.0, shortfall - (new_end - last.end) / last.speed)

        if shortfall > tolerance and new_start > 1e-6:
            add_bwd = min(new_start, shortfall * last.speed)
            new_start = max(0.0, round(new_start - add_bwd, 4))
            shortfall = max(0.0, shortfall - (last.start - new_start) / last.speed)

        if new_start != last.start or new_end != last.end:
            normalized_segments[-1] = ClipSegment(
                clip_filename=last.clip_filename,
                start=new_start,
                end=new_end,
                speed=last.speed,
                ambient_volume=last.ambient_volume,
                reason=last.reason,
            )

        # Step 2b: If still short beyond tolerance, append valid clip segments.
        total_duration = sum(seg.output_duration for seg in normalized_segments)
        shortfall = target_duration - total_duration
        max_clip_dur = max(c.duration for c in clips)
        max_appends = max(200, int(math.ceil(target_duration / max_clip_dur)) + 10)
        stop_threshold = max(tolerance, 1e-3)
        appends = 0
        while shortfall > stop_threshold and appends < max_appends:
            appends += 1
            last_name = normalized_segments[-1].clip_filename
            ext_clip = _pick_extension_clip(clips, last_name)
            take = min(shortfall, ext_clip.duration)
            end_ts = min(ext_clip.duration, round(take, 4))
            if end_ts <= 0.0:
                end_ts = ext_clip.duration
            normalized_segments.append(
                ClipSegment(
                    clip_filename=ext_clip.filename,
                    start=0.0,
                    end=end_ts,
                    speed=1.0,
                    ambient_volume=0.0,
                    reason="Auto-extended within clip bounds to match voiceover duration.",
                )
            )
            total_duration = sum(seg.output_duration for seg in normalized_segments)
            shortfall = target_duration - total_duration

    normalized = Timeline(
        voiceover_file=timeline.voiceover_file,
        voiceover_duration=round(target_duration, 4),
        target_width=timeline.target_width,
        target_height=timeline.target_height,
        target_fps=timeline.target_fps,
        voiceover_volume=1.0,
        segments=normalized_segments,
        editorial_notes=timeline.editorial_notes,
    )

    final_delta = abs(normalized.total_duration - target_duration)
    if final_delta > tolerance + 1e-3:
        raise ValueError(
            f"Unable to normalize timeline duration ({normalized.total_duration:.3f}s) "
            f"within ±{tolerance:.3f}s of target ({target_duration:.3f}s)."
        )

    logger.info(
        "Validated timeline: %d segment(s), total_duration=%.3fs (target=%.3fs, delta=%+.3fs).",
        len(normalized.segments),
        normalized.total_duration,
        target_duration,
        normalized.total_duration - target_duration,
    )
    return normalized


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown code fences around JSON text."""
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _parse_timeline_response(response: Any) -> Timeline:
    """Parse a google-genai response into a validated Timeline model."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, Timeline):
        return parsed
    if isinstance(parsed, dict):
        return Timeline.model_validate(parsed)

    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RuntimeError(
            "Gemini returned an empty response while generating the editing timeline."
        )

    cleaned = _strip_markdown_fences(raw_text)
    try:
        return Timeline.model_validate_json(cleaned)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to parse Gemini response into Timeline schema: {exc}"
        ) from exc


def generate_timeline(
    transcript: TranscriptResult,
    clips: List[ClipMetadata],
    output_path: Path,
    model: str = DEFAULT_MODEL,
    fix_instructions: Optional[str] = None,
    previous_timeline: Optional[Timeline] = None,
) -> Timeline:
    """Generate, validate, and persist an editing ``Timeline`` using Gemini.

    Calls Gemini Structured Outputs (``response_mime_type="application/json"``,
    ``response_schema=Timeline``) via ``google-genai``, deterministically
    validates and normalizes the result against actual clip bounds and
    voiceover duration, writes pretty-printed JSON to ``output_path``, and
    returns the final :class:`Timeline`.

    Args:
        transcript: Structured voiceover transcript from Stage 1.
        clips: Probed video clips from :func:`discover_clips`.
        output_path: Destination file path for ``timeline.json``.
        model: Gemini model name (default ``"gemini-2.5-flash"``; also supports
            ``"gemini-2.5-pro"``).
        fix_instructions: Optional QA Validator feedback for retry attempts.
        previous_timeline: Optional prior ``Timeline`` to revise on retries.

    Returns:
        Validated and normalized :class:`Timeline`.

    Raises:
        ValueError: If ``clips`` is empty or validation fails.
        ImportError: If ``google-genai`` is not installed.
        RuntimeError: If the Gemini API call fails or returns invalid output.
    """
    if not clips:
        raise ValueError("Cannot generate timeline: no video clips were provided.")

    genai_mod = genai
    types_mod = types
    if genai_mod is None or types_mod is None:
        try:
            from google import genai as _genai
            from google.genai import types as _types

            genai_mod = _genai
            types_mod = _types
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required for generate_timeline(). "
                "Install it with: pip install google-genai"
            ) from exc

    system_instruction = build_system_prompt()
    user_prompt = build_user_prompt(
        transcript=transcript,
        clips=clips,
        fix_instructions=fix_instructions,
        previous_timeline=previous_timeline,
    )

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key and not os.environ.get("GOOGLE_API_KEY"):
        logger.warning(
            "GEMINI_API_KEY is not set in environment; relying on genai.Client() defaults."
        )

    logger.info(
        "Calling Gemini Director (model=%s, clips=%d, voiceover=%.2fs, retry=%s).",
        model,
        len(clips),
        transcript.duration,
        bool(fix_instructions),
    )

    try:
        client = genai_mod.Client(api_key=api_key) if api_key else genai_mod.Client()
        config = types_mod.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=Timeline,
            temperature=0.3,
        )
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Gemini API request failed for model '{model}': {exc}"
        ) from exc

    raw_timeline = _parse_timeline_response(response)

    # Ensure voiceover_file matches the actual audio basename inside day_dir.
    expected_vo_name = Path(transcript.audio_file).name
    if expected_vo_name and raw_timeline.voiceover_file != expected_vo_name:
        raw_timeline = raw_timeline.model_copy(update={"voiceover_file": expected_vo_name})

    normalized = validate_and_normalize_timeline(
        timeline=raw_timeline,
        clips=clips,
        target_duration=transcript.duration,
        tolerance=DEFAULT_DURATION_TOLERANCE,
    )

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(normalized.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info("Saved normalized timeline to '%s'.", dest)

    return normalized
