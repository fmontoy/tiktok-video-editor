"""Stage 3: Deterministic Render Engine for TikTok Auto-Editor.

Transforms a validated ``Timeline`` and ``subtitles.srt`` into a crisp,
9:16 vertical ``output.mp4`` (1080x1920, H.264/AAC, yuv420p, -14 LUFS) using
MoviePy v2.x, Pillow RGBA subtitle overlays (no ImageMagick or libass required),
and FFmpeg loudness normalization.
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

from schemas import ClipSegment, Timeline

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional when only SRT/FFmpeg helpers are used
    np = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - optional when only SRT/FFmpeg helpers are used
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

try:
    from moviepy import (
        AudioFileClip,
        CompositeAudioClip,
        CompositeVideoClip,
        ImageClip,
        VideoFileClip,
        afx,
        concatenate_videoclips,
        vfx,
    )
except ImportError:  # pragma: no cover - allows importing editor without moviepy installed
    AudioFileClip = None  # type: ignore[assignment]
    CompositeAudioClip = None  # type: ignore[assignment]
    CompositeVideoClip = None  # type: ignore[assignment]
    ImageClip = None  # type: ignore[assignment]
    VideoFileClip = None  # type: ignore[assignment]
    afx = None  # type: ignore[assignment]
    concatenate_videoclips = None  # type: ignore[assignment]
    vfx = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Matches SRT cue timestamp lines: HH:MM:SS,mmm --> HH:MM:SS,mmm (also tolerates '.' ms sep)
_SRT_TIMESTAMP_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})(?:\s+.*)?$"
)

# Candidate bold sans-serif system fonts across macOS, Linux, and Windows
_BOLD_FONT_CANDIDATES: Tuple[str, ...] = (
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
    # Windows
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "arialbd.ttf",
)


def _srt_time_to_seconds(hours: str, minutes: str, seconds: str, millis: str) -> float:
    """Convert parsed SRT timestamp components to floating-point seconds."""
    # Pad/normalize millisecond component (e.g. '5' -> 500ms, '50' -> 500ms, '050' -> 50ms)
    ms_padded = millis.ljust(3, "0")[:3]
    return (
        int(hours) * 3600.0
        + int(minutes) * 60.0
        + int(seconds)
        + int(ms_padded) / 1000.0
    )


def parse_srt(srt_path: Union[Path, str]) -> List[Tuple[float, float, str]]:
    """Parse a standard ``.srt`` subtitle file into ``(start_sec, end_sec, text)`` tuples.

    Args:
        srt_path: Path to the UTF-8 SRT file.

    Returns:
        List of ``(start_seconds, end_seconds, text)`` cues ordered by start time.

    Raises:
        FileNotFoundError: If ``srt_path`` does not exist.
    """
    path = Path(srt_path)
    if not path.is_file():
        raise FileNotFoundError(f"SRT subtitle file not found: {path}")

    raw_content = path.read_text(encoding="utf-8-sig")
    normalized = raw_content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    blocks = re.split(r"\n\s*\n", normalized)
    cues: List[Tuple[float, float, str]] = []

    for block_idx, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue

        # Find the timestamp line (usually index 1 after cue number, or index 0 if unnumbered)
        ts_line_idx: Optional[int] = None
        ts_match: Optional[re.Match[str]] = None
        for idx, line in enumerate(lines):
            match = _SRT_TIMESTAMP_RE.match(line)
            if match is not None:
                ts_line_idx = idx
                ts_match = match
                break

        if ts_match is None or ts_line_idx is None:
            logger.warning("Skipping malformed SRT block #%d in %s", block_idx, path.name)
            continue

        start_sec = _srt_time_to_seconds(
            ts_match.group(1), ts_match.group(2), ts_match.group(3), ts_match.group(4)
        )
        end_sec = _srt_time_to_seconds(
            ts_match.group(5), ts_match.group(6), ts_match.group(7), ts_match.group(8)
        )

        text_lines = [line for line in lines[ts_line_idx + 1 :] if line]
        text = "\n".join(text_lines).strip()

        if not text:
            logger.debug("Skipping empty text in SRT block #%d", block_idx)
            continue
        if end_sec <= start_sec:
            logger.warning(
                "Skipping SRT block #%d with non-positive duration (%.3f -> %.3f)",
                block_idx,
                start_sec,
                end_sec,
            )
            continue

        cues.append((round(start_sec, 3), round(end_sec, 3), text))

    cues.sort(key=lambda item: (item[0], item[1]))
    logger.debug("Parsed %d subtitle cue(s) from %s", len(cues), path.name)
    return cues


def _get_clip_dimensions(clip: Any) -> Tuple[int, int]:
    """Safely extract positive integer ``(width, height)`` from a MoviePy clip.

    Also inspects decoded frame dimensions when rotation metadata is present so
    downstream scaling and center-cropping match the actual oriented pixel grid.
    """
    src_w: Optional[int] = None
    src_h: Optional[int] = None

    size = getattr(clip, "size", None)
    if (
        isinstance(size, (tuple, list))
        and len(size) == 2
        and isinstance(size[0], (int, float))
        and isinstance(size[1], (int, float))
        and size[0] > 0
        and size[1] > 0
    ):
        src_w, src_h = int(round(size[0])), int(round(size[1]))
    else:
        w = getattr(clip, "w", None)
        h = getattr(clip, "h", None)
        if (
            isinstance(w, (int, float))
            and isinstance(h, (int, float))
            and w > 0
            and h > 0
        ):
            src_w, src_h = int(round(w)), int(round(h))

    if src_w is None or src_h is None:
        raise ValueError(f"Could not determine positive (width, height) for clip: {clip!r}")

    rotation = getattr(clip, "rotation", 0)
    if isinstance(rotation, (int, float)) and (int(round(rotation)) % 360) != 0:
        logger.debug(
            "Clip carries rotation metadata (%s deg); reported dimensions=%dx%d",
            rotation,
            src_w,
            src_h,
        )
        get_frame = getattr(clip, "get_frame", None)
        if callable(get_frame):
            try:
                frame = get_frame(0)
                shape = getattr(frame, "shape", None)
                if (
                    isinstance(shape, tuple)
                    and len(shape) >= 2
                    and isinstance(shape[0], int)
                    and isinstance(shape[1], int)
                    and shape[0] > 0
                    and shape[1] > 0
                ):
                    frame_h, frame_w = shape[0], shape[1]
                    if (frame_w, frame_h) != (src_w, src_h):
                        logger.info(
                            "Rotation metadata mismatch detected (rotation=%s): "
                            "using decoded frame size %dx%d instead of %dx%d",
                            rotation,
                            frame_w,
                            frame_h,
                            src_w,
                            src_h,
                        )
                        src_w, src_h = frame_w, frame_h
            except Exception as exc:  # pragma: no cover - defensive guard
                logger.debug("Skipping frame-0 dimension probe on rotated clip: %s", exc)

    return src_w, src_h


def fit_vertical(clip: Any, target_width: int = 1080, target_height: int = 1920) -> Any:
    """Scale and center-crop a clip to exact 9:16 vertical dimensions with zero stretching.

    Preserves aspect ratio by scaling the clip so it completely covers
    ``target_width x target_height`` (CSS ``object-fit: cover`` semantics), then
    center-crops to exact ``target_width x target_height`` with zero black bars.

    Args:
        clip: A MoviePy v2 video clip.
        target_width: Output frame width in pixels (default ``1080``).
        target_height: Output frame height in pixels (default ``1920``).

    Returns:
        Transformed MoviePy v2 clip sized to exact ``(target_width, target_height)``.
    """
    if target_width <= 0 or target_height <= 0:
        raise ValueError(
            f"Target dimensions must be positive integers, got {target_width}x{target_height}"
        )

    src_w, src_h = _get_clip_dimensions(clip)

    if src_w == target_width and src_h == target_height:
        return clip

    src_aspect = src_w / float(src_h)
    target_aspect = target_width / float(target_height)

    if math.isclose(src_aspect, target_aspect, rel_tol=1e-4):
        scaled_w = target_width
        scaled_h = target_height
    elif src_aspect > target_aspect:
        # Wider than target (e.g. 16:9 landscape -> 9:16): match height, crop sides
        scaled_h = target_height
        scaled_w = max(target_width, int(round(target_height * src_aspect)))
    else:
        # Taller than target: match width, crop top/bottom
        scaled_w = target_width
        scaled_h = max(target_height, int(round(target_width / src_aspect)))

    result = clip
    if (scaled_w, scaled_h) != (src_w, src_h):
        result = result.resized(new_size=(scaled_w, scaled_h))

    if (scaled_w, scaled_h) != (target_width, target_height):
        x1 = (scaled_w - target_width) // 2
        y1 = (scaled_h - target_height) // 2
        x2 = x1 + target_width
        y2 = y1 + target_height
        result = result.cropped(x1=x1, y1=y1, x2=x2, y2=y2)

    return result


def normalize_audio_loudness(
    input_video: Union[Path, str],
    output_video: Union[Path, str],
    target_lufs: float = -14.0,
    true_peak: float = -1.5,
    lra: float = 11.0,
) -> Path:
    """Normalize final video audio loudness to ``-14 LUFS`` via FFmpeg without re-encoding video.

    Runs FFmpeg with ``-c:v copy``, ``loudnorm``, ``-c:a aac -b:a 192k -ar 48000``,
    and ``-movflags +faststart``.

    Args:
        input_video: Source MP4 path.
        output_video: Destination MP4 path (may equal ``input_video`` for in-place update).
        target_lufs: Integrated loudness target in LUFS (default ``-14.0``).
        true_peak: Maximum true peak in dBTP (default ``-1.5``).
        lra: Loudness range target in LU (default ``11.0``).

    Returns:
        Path to the loudness-normalized ``output_video``.

    Raises:
        FileNotFoundError: If ``input_video`` does not exist.
        RuntimeError: If FFmpeg is unavailable or exits with a non-zero status.
    """
    src = Path(input_video)
    dst = Path(output_video)

    if not src.is_file():
        raise FileNotFoundError(f"Input video for loudness normalization not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    in_place = src.resolve() == dst.resolve()

    temp_target: Optional[Path] = None
    if in_place:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp_loudnorm_", suffix=dst.suffix or ".mp4", dir=str(dst.parent)
        )
        os.close(fd)
        temp_target = Path(tmp_name)
        ffmpeg_out = temp_target
    else:
        ffmpeg_out = dst

    loudnorm_filter = f"loudnorm=I={target_lufs:g}:TP={true_peak:g}:LRA={lra:g}"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-c:v",
        "copy",
        "-af",
        loudnorm_filter,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(ffmpeg_out),
    ]

    logger.info(
        "Normalizing audio loudness (%s): %s -> %s",
        loudnorm_filter,
        src.name,
        dst.name,
    )

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        if temp_target is not None and temp_target.exists():
            temp_target.unlink(missing_ok=True)
        raise RuntimeError(
            "FFmpeg binary not found on PATH. Install FFmpeg (e.g. `brew install ffmpeg`)."
        ) from exc

    if proc.returncode != 0:
        if temp_target is not None and temp_target.exists():
            temp_target.unlink(missing_ok=True)
        stderr_msg = (proc.stderr or "").strip()
        raise RuntimeError(
            f"FFmpeg loudnorm failed (exit code {proc.returncode}): {stderr_msg}"
        )

    if not ffmpeg_out.is_file() or ffmpeg_out.stat().st_size == 0:
        if temp_target is not None and temp_target.exists():
            temp_target.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg loudnorm completed but produced an empty or missing file: {ffmpeg_out}"
        )

    if temp_target is not None:
        os.replace(temp_target, dst)

    return dst


def _load_bold_font(font_size: int) -> Any:
    """Auto-discover a bold sans-serif system font, falling back to Pillow's default font."""
    if ImageFont is None:  # pragma: no cover
        raise ImportError("Pillow is required to load subtitle fonts. Install with: pip install Pillow")

    for candidate in _BOLD_FONT_CANDIDATES:
        is_abs_path = os.path.isabs(candidate) or "/" in candidate or "\\" in candidate
        if is_abs_path and not os.path.isfile(candidate):
            continue
        try:
            # For macOS TTC collections (e.g. Helvetica.ttc), index 1 is Bold when available.
            if candidate.lower().endswith(".ttc"):
                try:
                    return ImageFont.truetype(candidate, size=font_size, index=1)
                except OSError:
                    return ImageFont.truetype(candidate, size=font_size, index=0)
            return ImageFont.truetype(candidate, size=font_size)
        except OSError:
            continue

    logger.warning(
        "No bold sans-serif system font found; falling back to Pillow default font."
    )
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow < 10.1 does not accept size=
        return ImageFont.load_default()


def _measure_text_width(draw: Any, text: str, font: Any, stroke_width: int) -> int:
    """Measure pixel width of ``text`` including stroke width."""
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return int(bbox[2] - bbox[0])


def _wrap_caption_lines(
    text: str,
    draw: Any,
    font: Any,
    max_width: int,
    stroke_width: int,
) -> List[str]:
    """Word-wrap caption text cleanly so no line exceeds ``max_width`` pixels."""
    wrapped: List[str] = []
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]

    for paragraph in paragraphs:
        words = paragraph.split()
        if not words:
            continue

        current_line = ""
        for word in words:
            candidate = f"{current_line} {word}".strip() if current_line else word
            if _measure_text_width(draw, candidate, font, stroke_width) <= max_width:
                current_line = candidate
                continue

            if current_line:
                wrapped.append(current_line)
                current_line = ""

            # If a single word alone fits within max_width, start the next line with it
            if _measure_text_width(draw, word, font, stroke_width) <= max_width:
                current_line = word
            else:
                # Hard-break an overly long unbroken token character by character
                chunk = ""
                for ch in word:
                    test_chunk = chunk + ch
                    if (
                        chunk
                        and _measure_text_width(draw, test_chunk, font, stroke_width) > max_width
                    ):
                        wrapped.append(chunk)
                        chunk = ch
                    else:
                        chunk = test_chunk
                current_line = chunk

        if current_line:
            wrapped.append(current_line)

    return wrapped


def render_subtitle_overlay(
    text: str,
    target_width: int = 1080,
    target_height: int = 1920,
    y_ratio: float = 0.65,
    max_width_ratio: float = 0.84,
) -> Tuple[Any, int]:
    """Render a TikTok-style transparent RGBA subtitle overlay using Pillow.

    Features bold white sans-serif text, crisp black outline stroke, subtle drop
    shadow, clean word-wrapping within ``int(target_width * max_width_ratio)``,
    horizontal centering, and vertical placement centered at ``~65%`` height.

    Args:
        text: Caption text to render.
        target_width: Target video frame width (default ``1080``).
        target_height: Target video frame height (default ``1920``).
        y_ratio: Vertical center anchor as a fraction of ``target_height`` (default ``0.65``).
        max_width_ratio: Max text block width as a fraction of ``target_width`` (default ``0.84``).

    Returns:
        Tuple of ``(rgba_numpy_array, y_top_px)`` ready for ``ImageClip(..., transparent=True)``.
    """
    if Image is None or ImageDraw is None or ImageFont is None or np is None:
        raise ImportError(
            "Pillow and numpy are required to render subtitle overlays. "
            "Install with: pip install Pillow numpy"
        )

    max_text_width = max(100, int(target_width * max_width_ratio))
    base_font_size = max(28, int(round(target_width * 0.068)))
    min_font_size = max(22, int(round(base_font_size * 0.55)))

    scratch_img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    scratch_draw = ImageDraw.Draw(scratch_img)

    # Fit font size so single long words don't get awkwardly split when shrinking suffices
    font_size = base_font_size
    font = _load_bold_font(font_size)
    stroke_width = max(3, int(round(font_size * 0.11)))

    longest_word = max((w for w in text.split()), key=len, default="")
    while (
        longest_word
        and font_size > min_font_size
        and _measure_text_width(scratch_draw, longest_word, font, stroke_width) > max_text_width
    ):
        font_size = max(min_font_size, font_size - 4)
        font = _load_bold_font(font_size)
        stroke_width = max(3, int(round(font_size * 0.11)))

    lines = _wrap_caption_lines(text, scratch_draw, font, max_text_width, stroke_width)
    if not lines:
        empty = np.zeros((2, target_width, 4), dtype=np.uint8)
        return empty, int(target_height * y_ratio)

    shadow_dx = max(2, int(round(font_size * 0.05)))
    shadow_dy = max(3, int(round(font_size * 0.07)))
    line_spacing = max(8, int(round(font_size * 0.20)))
    pad_y = stroke_width + shadow_dy + 10

    line_metrics: List[Tuple[str, Tuple[int, int, int, int], int, int]] = []
    total_text_height = 0
    for idx, line in enumerate(lines):
        bbox = scratch_draw.textbbox((0, 0), line, font=font, stroke_width=stroke_width)
        line_w = int(bbox[2] - bbox[0])
        line_h = int(bbox[3] - bbox[1])
        line_metrics.append((line, bbox, line_w, line_h))
        total_text_height += line_h
        if idx < len(lines) - 1:
            total_text_height += line_spacing

    overlay_height = max(2, total_text_height + 2 * pad_y)
    overlay_img = Image.new("RGBA", (target_width, overlay_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay_img)

    cursor_y = pad_y
    for line, bbox, line_w, line_h in line_metrics:
        # Center horizontally within target_width, compensating for left glyph bearing
        draw_x = int(round((target_width - line_w) / 2.0)) - int(bbox[0])
        draw_y = cursor_y - int(bbox[1])

        # Subtle drop shadow
        draw.text(
            (draw_x + shadow_dx, draw_y + shadow_dy),
            line,
            font=font,
            fill=(0, 0, 0, 175),
            stroke_width=stroke_width,
            stroke_fill=(0, 0, 0, 150),
        )
        # Main bold white text with crisp black outline
        draw.text(
            (draw_x, draw_y),
            line,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=stroke_width,
            stroke_fill=(0, 0, 0, 255),
        )
        cursor_y += line_h + line_spacing

    center_y = int(round(target_height * y_ratio))
    y_top = max(0, min(target_height - overlay_height, center_y - overlay_height // 2))

    rgba_array = np.array(overlay_img, dtype=np.uint8)
    return rgba_array, y_top


def _require_moviepy() -> None:
    """Verify MoviePy v2 symbols are available before rendering."""
    missing = [
        name
        for name, obj in (
            ("VideoFileClip", VideoFileClip),
            ("AudioFileClip", AudioFileClip),
            ("CompositeVideoClip", CompositeVideoClip),
            ("CompositeAudioClip", CompositeAudioClip),
            ("ImageClip", ImageClip),
            ("concatenate_videoclips", concatenate_videoclips),
            ("vfx", vfx),
        )
        if obj is None
    ]
    if missing:
        raise ImportError(
            "moviepy>=2.1.1 is required to render video (missing: "
            + ", ".join(missing)
            + "). Install with: pip install 'moviepy>=2.1.1'"
        )


def _close_clip_safely(clip: Any) -> None:
    """Close a MoviePy clip without raising errors during cleanup."""
    close_fn = getattr(clip, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            logger.debug("Ignored error closing clip %r: %s", clip, exc)


def _process_segment(
    segment: ClipSegment,
    clip_path: Path,
    target_width: int,
    target_height: int,
    opened_clips: List[Any],
) -> Any:
    """Load, safely trim, speed-adjust, mix/mute ambient audio, and fit a single segment."""
    source_clip = VideoFileClip(str(clip_path))
    opened_clips.append(source_clip)

    raw_duration = float(getattr(source_clip, "duration", 0.0) or 0.0)
    if raw_duration <= 0.0:
        raise ValueError(f"Clip has non-positive duration ({raw_duration}s): {clip_path}")

    safe_start = max(0.0, min(segment.start, max(0.0, raw_duration - 0.02)))
    safe_end = min(segment.end, raw_duration)
    if safe_end <= safe_start:
        raise ValueError(
            f"Segment bounds [{segment.start}, {segment.end}] are invalid for "
            f"{segment.clip_filename} (actual duration={raw_duration:.3f}s)"
        )

    if safe_start != segment.start or safe_end != segment.end:
        logger.warning(
            "Clamped segment %s bounds [%.3f, %.3f] -> [%.3f, %.3f] (clip duration=%.3fs)",
            segment.clip_filename,
            segment.start,
            segment.end,
            safe_start,
            safe_end,
            raw_duration,
        )

    seg_clip = source_clip.subclipped(safe_start, safe_end)
    opened_clips.append(seg_clip)

    speed_changed = not math.isclose(segment.speed, 1.0, rel_tol=1e-4, abs_tol=1e-4)

    # Handle ambient audio: mute cleanly when ambient_volume == 0.0, or duck when > 0.0
    if segment.ambient_volume <= 0.0 or getattr(seg_clip, "audio", None) is None:
        if hasattr(seg_clip, "without_audio"):
            seg_clip = seg_clip.without_audio()
        else:
            seg_clip = seg_clip.with_audio(None)
        opened_clips.append(seg_clip)

        if speed_changed:
            seg_clip = seg_clip.with_effects([vfx.MultiplySpeed(segment.speed)])
            opened_clips.append(seg_clip)
    else:
        if speed_changed:
            seg_clip = seg_clip.with_effects([vfx.MultiplySpeed(segment.speed)])
            opened_clips.append(seg_clip)

        seg_clip = seg_clip.with_volume_scaled(segment.ambient_volume)
        opened_clips.append(seg_clip)

    seg_clip = fit_vertical(seg_clip, target_width=target_width, target_height=target_height)
    opened_clips.append(seg_clip)
    return seg_clip


def _build_subtitle_clips(
    cues: Sequence[Tuple[float, float, str]],
    final_duration: float,
    target_width: int,
    target_height: int,
    opened_clips: List[Any],
) -> List[Any]:
    """Create positioned MoviePy v2 ``ImageClip`` overlays for each SRT subtitle cue."""
    caption_clips: List[Any] = []
    for start_sec, end_sec, text in cues:
        if start_sec >= final_duration:
            continue
        clamped_start = max(0.0, start_sec)
        clamped_end = min(end_sec, final_duration)
        cue_duration = clamped_end - clamped_start
        if cue_duration <= 0.01:
            continue

        rgba_array, y_top = render_subtitle_overlay(
            text=text,
            target_width=target_width,
            target_height=target_height,
            y_ratio=0.65,
            max_width_ratio=0.84,
        )
        img_clip = ImageClip(rgba_array, transparent=True)
        img_clip = (
            img_clip.with_position(("center", y_top))
            .with_start(clamped_start)
            .with_duration(cue_duration)
        )
        opened_clips.append(img_clip)
        caption_clips.append(img_clip)

    return caption_clips


def render_video(
    timeline: Timeline,
    day_dir: Union[Path, str],
    subtitles_path: Union[Path, str],
    output_path: Union[Path, str],
    fps: int = 30,
) -> Path:
    """Deterministically render ``output.mp4`` from a ``Timeline`` and ``subtitles.srt``.

    Pipeline steps:
      1. Loads each ``ClipSegment`` from ``day_dir / segment.clip_filename``.
      2. Safely trims ``[segment.start, segment.end]`` within source clip duration.
      3. Applies speed adjustments via MoviePy v2 ``vfx.MultiplySpeed`` and ducks or
         mutes ambient audio per ``segment.ambient_volume``.
      4. Fits every clip to exact ``target_width x target_height`` (9:16) with zero
         stretching and zero black bars via :func:`fit_vertical`.
      5. Concatenates clips using hard cuts ONLY (``method="compose"``).
      6. Mixes ducked ambient audio with the voiceover track at ``timeline.voiceover_volume``
         and aligns duration cleanly to avoid trailing black frames or audio overhang.
      7. Composites Pillow-rendered TikTok-style captions at ~65% vertical height.
      8. Exports intermediate H.264/AAC MP4 (``yuv420p``, ``+faststart``) and normalizes
         audio loudness to ``-14 LUFS`` via :func:`normalize_audio_loudness`.

    Args:
        timeline: Validated ``Timeline`` blueprint from Stage 2.
        day_dir: Directory containing raw video clips and the voiceover file.
        subtitles_path: Path to the ``.srt`` subtitles file from Stage 1.
        output_path: Destination path for the final rendered MP4.
        fps: Output video frames per second (default ``30``).

    Returns:
        Path to the final loudness-normalized ``output_path``.
    """
    _require_moviepy()

    day_path = Path(day_dir)
    srt_path = Path(subtitles_path)
    out_path = Path(output_path)

    if fps <= 0:
        raise ValueError(f"fps must be a positive integer, got {fps}")
    if not timeline.segments:
        raise ValueError("Timeline contains no segments to render.")

    voiceover_path = day_path / timeline.voiceover_file
    if not voiceover_path.is_file():
        raise FileNotFoundError(f"Voiceover audio file not found: {voiceover_path}")

    # Validate all referenced clip files exist before starting heavy decoding
    segment_paths: List[Tuple[ClipSegment, Path]] = []
    for seg in timeline.segments:
        clip_path = day_path / seg.clip_filename
        if not clip_path.is_file():
            raise FileNotFoundError(f"Timeline clip file not found: {clip_path}")
        segment_paths.append((seg, clip_path))

    cues = parse_srt(srt_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    opened_clips: List[Any] = []
    temp_video_path: Optional[Path] = None
    temp_audio_path: Optional[Path] = None

    try:
        logger.info(
            "Rendering %d timeline segment(s) -> %s (%dx%d @ %dfps)",
            len(segment_paths),
            out_path.name,
            timeline.target_width,
            timeline.target_height,
            fps,
        )

        # 1-4. Load, trim, speed-adjust, audio-duck/mute, and vertical-fit each clip
        processed_clips: List[Any] = []
        for idx, (seg, clip_path) in enumerate(segment_paths, start=1):
            logger.debug(
                "Processing segment %d/%d: %s [%.2f -> %.2f] speed=%.2fx ambient=%.2f",
                idx,
                len(segment_paths),
                seg.clip_filename,
                seg.start,
                seg.end,
                seg.speed,
                seg.ambient_volume,
            )
            seg_clip = _process_segment(
                segment=seg,
                clip_path=clip_path,
                target_width=timeline.target_width,
                target_height=timeline.target_height,
                opened_clips=opened_clips,
            )
            processed_clips.append(seg_clip)

        # 5. Hard cuts ONLY concatenation (no transitions)
        video_track = concatenate_videoclips(processed_clips, method="compose")
        opened_clips.append(video_track)

        # 6. Voiceover & duration alignment
        voiceover_clip = AudioFileClip(str(voiceover_path))
        opened_clips.append(voiceover_clip)

        if not math.isclose(timeline.voiceover_volume, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            voiceover_clip = voiceover_clip.with_volume_scaled(timeline.voiceover_volume)
            opened_clips.append(voiceover_clip)

        vo_duration_raw = getattr(voiceover_clip, "duration", None)
        vo_duration = (
            float(vo_duration_raw)
            if isinstance(vo_duration_raw, (int, float)) and vo_duration_raw > 0
            else float(timeline.voiceover_duration)
        )

        vid_duration_raw = getattr(video_track, "duration", None)
        vid_duration = (
            float(vid_duration_raw)
            if isinstance(vid_duration_raw, (int, float)) and vid_duration_raw > 0
            else float(timeline.total_duration)
        )

        # Align video and voiceover duration cleanly so there are zero trailing black frames
        if vid_duration > vo_duration + 0.005:
            logger.debug(
                "Trimming concatenated video track %.3fs -> %.3fs to match voiceover",
                vid_duration,
                vo_duration,
            )
            video_track = video_track.subclipped(0.0, vo_duration)
            opened_clips.append(video_track)
            final_duration = vo_duration
        elif vo_duration > vid_duration + 0.02:
            # Hold final frame smoothly to avoid black frames if video is slightly shorter
            gap = vo_duration - vid_duration
            extended = False
            get_frame = getattr(video_track, "get_frame", None)
            if callable(get_frame):
                try:
                    sample_t = max(0.0, vid_duration - (1.0 / float(fps)))
                    last_frame = get_frame(sample_t)
                    shape = getattr(last_frame, "shape", None)
                    if (
                        isinstance(shape, tuple)
                        and len(shape) >= 2
                        and isinstance(shape[0], int)
                        and isinstance(shape[1], int)
                    ):
                        logger.debug(
                            "Extending final frame by %.3fs to match voiceover (%.3fs)",
                            gap,
                            vo_duration,
                        )
                        freeze_clip = ImageClip(last_frame).with_duration(gap)
                        opened_clips.append(freeze_clip)
                        video_track = concatenate_videoclips(
                            [video_track, freeze_clip], method="compose"
                        )
                        opened_clips.append(video_track)
                        final_duration = vo_duration
                        extended = True
                except Exception as exc:  # pragma: no cover - defensive guard
                    logger.debug("Could not create trailing freeze-frame: %s", exc)
            if not extended:
                final_duration = vid_duration
        else:
            final_duration = min(vid_duration, vo_duration)

        # Composite ambient audio + voiceover track
        audio_tracks: List[Any] = []
        ambient_audio = getattr(video_track, "audio", None)
        if ambient_audio is not None:
            amb_dur = getattr(ambient_audio, "duration", None)
            if isinstance(amb_dur, (int, float)) and amb_dur > final_duration:
                ambient_audio = ambient_audio.subclipped(0.0, final_duration)
                opened_clips.append(ambient_audio)
            audio_tracks.append(ambient_audio)

        vo_track = voiceover_clip
        if vo_duration > final_duration:
            vo_track = vo_track.subclipped(0.0, final_duration)
            opened_clips.append(vo_track)
        audio_tracks.append(vo_track)

        if len(audio_tracks) > 1:
            mixed_audio = CompositeAudioClip(audio_tracks).with_duration(final_duration)
            opened_clips.append(mixed_audio)
        else:
            mixed_audio = audio_tracks[0].with_duration(final_duration)
            opened_clips.append(mixed_audio)

        if getattr(mixed_audio, "fps", None) is None and hasattr(mixed_audio, "with_fps"):
            mixed_audio = mixed_audio.with_fps(48000)
            opened_clips.append(mixed_audio)

        # 7. Composite Pillow TikTok-style captions
        caption_clips = _build_subtitle_clips(
            cues=cues,
            final_duration=final_duration,
            target_width=timeline.target_width,
            target_height=timeline.target_height,
            opened_clips=opened_clips,
        )

        if caption_clips:
            composed_video = CompositeVideoClip(
                [video_track, *caption_clips],
                size=(timeline.target_width, timeline.target_height),
            ).with_duration(final_duration)
        else:
            composed_video = video_track.with_duration(final_duration)
        opened_clips.append(composed_video)

        final_clip = composed_video.with_audio(mixed_audio).with_fps(fps)
        opened_clips.append(final_clip)

        # 8. Export intermediate MP4, then normalize loudness to -14 LUFS
        fd_vid, tmp_vid_name = tempfile.mkstemp(
            prefix=".tmp_render_", suffix=".mp4", dir=str(out_path.parent)
        )
        os.close(fd_vid)
        temp_video_path = Path(tmp_vid_name)

        fd_aud, tmp_aud_name = tempfile.mkstemp(
            prefix=".tmp_audio_", suffix=".m4a", dir=str(out_path.parent)
        )
        os.close(fd_aud)
        temp_audio_path = Path(tmp_aud_name)
        temp_audio_path.unlink(missing_ok=True)  # MoviePy creates this path itself

        logger.info("Encoding intermediate video to %s...", temp_video_path.name)
        final_clip.write_videofile(
            str(temp_video_path),
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            audio_fps=48000,
            audio_bitrate="192k",
            preset="medium",
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            temp_audiofile=str(temp_audio_path),
            remove_temp=True,
            logger=None,
        )

        normalize_audio_loudness(
            input_video=temp_video_path,
            output_video=out_path,
            target_lufs=-14.0,
            true_peak=-1.5,
            lra=11.0,
        )
        logger.info("Render complete: %s (duration=%.2fs)", out_path, final_duration)
        return out_path
    finally:
        for clip in reversed(opened_clips):
            _close_clip_safely(clip)
        if temp_video_path is not None:
            temp_video_path.unlink(missing_ok=True)
        if temp_audio_path is not None:
            temp_audio_path.unlink(missing_ok=True)


__all__ = [
    "parse_srt",
    "fit_vertical",
    "normalize_audio_loudness",
    "render_subtitle_overlay",
    "render_video",
]
