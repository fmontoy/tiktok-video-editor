"""Stage 1: Local voiceover transcription, silence detection, and TikTok SRT generation.

Uses `faster-whisper` locally to extract segment-level and word-level timestamps,
detects silence gaps longer than a configurable threshold, writes `transcript.json`,
and generates punchy vertical-video captions in `subtitles.srt`.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from schemas import SilenceGap, TranscriptResult, TranscriptSegment, WordTimestamp

logger = logging.getLogger(__name__)

# Caption rhythm and timing defaults for vertical short-form video
PAUSE_BREAK_SECONDS: float = 0.45
MIN_CUE_DURATION_MS: int = 150
_STRONG_PUNCTUATION_ENDINGS: Tuple[str, ...] = (".", "?", "!", "…")
_TRAILING_CLOSERS: str = "\"'”’)]}"
_STANDALONE_PUNCTUATION_RE = re.compile(r"^[.,!?;:…]+$")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:…])")


def format_srt_timestamp(seconds: float) -> str:
    """Format a timestamp in seconds as an SRT timestamp (`HH:MM:SS,mmm`).

    Negative values are clamped to `00:00:00,000`. Rounding is performed in
    integer milliseconds so values like `1.9996` roll over cleanly to
    `00:00:02,000` rather than producing invalid `1000` milliseconds.
    """
    total_ms = int(round(max(0.0, float(seconds)) * 1000))
    return _format_srt_timestamp_ms(total_ms)


def _format_srt_timestamp_ms(total_ms: int) -> str:
    """Format a non-negative millisecond offset as `HH:MM:SS,mmm`."""
    clamped_ms = max(0, int(total_ms))
    hours, remainder = divmod(clamped_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def detect_silence_gaps(
    words: List[WordTimestamp],
    total_duration: float,
    min_gap_seconds: float = 0.6,
) -> List[SilenceGap]:
    """Detect silence gaps strictly longer than `min_gap_seconds`.

    Inspects:
    - Leading silence before the first spoken word.
    - Inter-word gaps between consecutive spoken words.
    - Trailing silence after the last spoken word up to `total_duration`.

    Args:
        words: Word-level timestamps from transcription.
        total_duration: Total audio duration in seconds.
        min_gap_seconds: Minimum silence duration (strictly greater than) to report.

    Returns:
        List of `SilenceGap` instances with `start`, `end`, and `duration`
        rounded to 3 decimal places.

    Raises:
        ValueError: If `total_duration < 0` or `min_gap_seconds < 0`.
    """
    if total_duration < 0:
        raise ValueError(f"total_duration must be non-negative, got {total_duration}")
    if min_gap_seconds < 0:
        raise ValueError(f"min_gap_seconds must be non-negative, got {min_gap_seconds}")

    gaps: List[SilenceGap] = []

    if not words:
        rounded_total = round(float(total_duration), 3)
        if rounded_total > min_gap_seconds:
            gaps.append(SilenceGap(start=0.0, end=rounded_total, duration=rounded_total))
        return gaps

    sorted_words = sorted(words, key=lambda w: (w.start, w.end))

    # Leading silence before the first word
    first_start = max(0.0, float(sorted_words[0].start))
    leading_duration = round(first_start, 3)
    if leading_duration > min_gap_seconds:
        gaps.append(
            SilenceGap(
                start=0.0,
                end=round(first_start, 3),
                duration=leading_duration,
            )
        )

    # Inter-word silence gaps
    cursor = max(first_start, float(sorted_words[0].end))
    for word in sorted_words[1:]:
        word_start = max(0.0, float(word.start))
        word_end = max(word_start, float(word.end))

        if word_start > cursor:
            gap_duration = round(word_start - cursor, 3)
            if gap_duration > min_gap_seconds:
                gaps.append(
                    SilenceGap(
                        start=round(cursor, 3),
                        end=round(word_start, 3),
                        duration=gap_duration,
                    )
                )

        if word_end > cursor:
            cursor = word_end

    # Trailing silence after the last word
    if total_duration > cursor:
        trailing_duration = round(float(total_duration) - cursor, 3)
        if trailing_duration > min_gap_seconds:
            gaps.append(
                SilenceGap(
                    start=round(cursor, 3),
                    end=round(float(total_duration), 3),
                    duration=trailing_duration,
                )
            )

    return gaps


def _extract_words_for_srt(transcript: TranscriptResult) -> List[WordTimestamp]:
    """Return normalized word timestamps for SRT generation.

    Prefers `transcript.words`, falls back to flattening `segment.words`, and
    finally splits `segment.text` proportionally across each segment's duration
    if word-level timestamps are unavailable.
    """
    raw_words: Sequence[WordTimestamp] = transcript.words
    if not raw_words and transcript.segments:
        nested_words = [w for seg in transcript.segments for w in seg.words]
        if nested_words:
            raw_words = nested_words

    cleaned: List[WordTimestamp] = []
    if raw_words:
        for item in raw_words:
            token = " ".join((item.word or "").split())
            if not token:
                continue
            start = max(0.0, float(item.start))
            end = max(start, float(item.end))
            cleaned.append(
                WordTimestamp(
                    word=token,
                    start=start,
                    end=end,
                    probability=item.probability,
                )
            )
    elif transcript.segments:
        for seg in transcript.segments:
            tokens = (seg.text or "").split()
            if not tokens:
                continue
            seg_start = max(0.0, float(seg.start))
            seg_end = max(seg_start, float(seg.end))
            seg_duration = seg_end - seg_start

            weights = [max(len(tok), 1) for tok in tokens]
            total_weight = sum(weights)
            current = seg_start
            for idx, (tok, weight) in enumerate(zip(tokens, weights)):
                if idx == len(tokens) - 1:
                    next_t = seg_end
                else:
                    next_t = current + (seg_duration * (weight / total_weight))
                cleaned.append(
                    WordTimestamp(
                        word=tok,
                        start=current,
                        end=max(current, next_t),
                        probability=None,
                    )
                )
                current = next_t

    # Merge stray standalone punctuation tokens onto the preceding word
    merged: List[WordTimestamp] = []
    for item in cleaned:
        if merged and _STANDALONE_PUNCTUATION_RE.match(item.word):
            prev = merged[-1]
            merged[-1] = WordTimestamp(
                word=f"{prev.word}{item.word}",
                start=prev.start,
                end=max(prev.end, item.end),
                probability=prev.probability,
            )
        else:
            merged.append(item)

    return merged


def _ends_with_strong_punctuation(word: str) -> bool:
    """Return True if a token ends a sentence/exclamation/question."""
    stripped = word.rstrip(_TRAILING_CLOSERS)
    return bool(stripped) and stripped.endswith(_STRONG_PUNCTUATION_ENDINGS)


def _format_caption_text(words: Sequence[WordTimestamp], uppercase: bool) -> str:
    """Join caption words cleanly and optionally uppercase for TikTok emphasis."""
    text = " ".join(w.word.strip() for w in words if w.word.strip())
    text = " ".join(text.split())
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return text.upper() if uppercase else text


def _normalize_cue_timings_ms(
    raw_cues: Sequence[Tuple[float, float, str]],
    min_cue_ms: int = MIN_CUE_DURATION_MS,
) -> List[Tuple[int, int, str]]:
    """Enforce strictly monotonic, non-overlapping cues with a minimum duration."""
    if not raw_cues:
        return []

    ms_cues: List[Tuple[int, int, str]] = [
        (
            max(0, int(round(start * 1000))),
            max(0, int(round(end * 1000))),
            text,
        )
        for start, end, text in raw_cues
    ]

    normalized: List[Tuple[int, int, str]] = []
    total = len(ms_cues)
    for idx, (start_ms, end_ms, text) in enumerate(ms_cues):
        if normalized:
            prev_end_ms = normalized[-1][1]
            if start_ms < prev_end_ms:
                start_ms = prev_end_ms

        desired_end_ms = max(end_ms, start_ms + min_cue_ms)

        if idx + 1 < total:
            next_start_ms = ms_cues[idx + 1][0]
            if next_start_ms >= start_ms + min_cue_ms:
                desired_end_ms = min(desired_end_ms, next_start_ms)
            else:
                # Tightly packed words: preserve minimum readability; the next
                # cue's start will advance to `desired_end_ms` on the next step.
                desired_end_ms = start_ms + min_cue_ms

        normalized.append((start_ms, desired_end_ms, text))

    return normalized


def generate_srt(
    transcript: TranscriptResult,
    srt_path: Path,
    max_words_per_line: int = 4,
    uppercase: bool = True,
) -> Path:
    """Generate a vertical short-form TikTok `.srt` subtitle file from a transcript.

    Groups word-level timestamps into crisp blocks of up to `max_words_per_line`
    words (breaking early on strong punctuation `.?!` or pauses `> 0.45s` for
    natural rhythm). Falls back cleanly to splitting `transcript.segments` if
    word-level timestamps are absent.

    Args:
        transcript: Structured transcript result.
        srt_path: Destination path for the `.srt` file.
        max_words_per_line: Maximum number of words per caption cue (typically 4-5).
        uppercase: If True, format captions in uppercase for short-form emphasis.

    Returns:
        Path to the written UTF-8 `.srt` file.

    Raises:
        ValueError: If `max_words_per_line < 1`.
    """
    if max_words_per_line < 1:
        raise ValueError(f"max_words_per_line must be >= 1, got {max_words_per_line}")

    srt_path = Path(srt_path)
    srt_path.parent.mkdir(parents=True, exist_ok=True)

    words = _extract_words_for_srt(transcript)
    if not words:
        logger.warning("Transcript contains no words or segments; writing empty SRT to %s", srt_path)
        srt_path.write_text("", encoding="utf-8")
        return srt_path

    raw_cues: List[Tuple[float, float, str]] = []
    current_group: List[WordTimestamp] = []

    def _flush_group() -> None:
        if not current_group:
            return
        caption_text = _format_caption_text(current_group, uppercase=uppercase)
        if caption_text:
            raw_cues.append((current_group[0].start, current_group[-1].end, caption_text))
        current_group.clear()

    for word in words:
        if current_group:
            pause = word.start - current_group[-1].end
            if len(current_group) >= max_words_per_line or pause > PAUSE_BREAK_SECONDS:
                _flush_group()

        current_group.append(word)

        if _ends_with_strong_punctuation(word.word):
            _flush_group()

    _flush_group()

    normalized_cues = _normalize_cue_timings_ms(raw_cues, min_cue_ms=MIN_CUE_DURATION_MS)

    srt_blocks: List[str] = []
    for index, (start_ms, end_ms, text) in enumerate(normalized_cues, start=1):
        start_ts = _format_srt_timestamp_ms(start_ms)
        end_ts = _format_srt_timestamp_ms(end_ms)
        srt_blocks.append(f"{index}\n{start_ts} --> {end_ts}\n{text}")

    content = "\n\n".join(srt_blocks) + ("\n" if srt_blocks else "")
    srt_path.write_text(content, encoding="utf-8")
    logger.info("Generated %d SRT caption cues at %s", len(srt_blocks), srt_path)
    return srt_path


def _import_whisper_model():
    """Lazily import `faster_whisper.WhisperModel` with an actionable error."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "faster-whisper is required to transcribe audio locally. "
            "Install it with: pip install faster-whisper"
        ) from exc
    return WhisperModel


def _decode_audio_ffmpeg(audio_path: Path, sample_rate: int = 16000) -> Any:
    """Decode an audio file into a 1D mono float32 NumPy array via FFmpeg.

    Used as a resilient fallback when `faster-whisper`'s internal PyAV
    `decode_audio` call fails under PyAV >= 16 (which removed `metadata_errors`).
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "numpy is required for FFmpeg audio decoding fallback. "
            "Install it with: pip install numpy"
        ) from exc

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode != 0:
        stderr_msg = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg failed to decode audio '{audio_path}' (exit {result.returncode}): {stderr_msg}"
        )
    if not result.stdout:
        raise RuntimeError(f"FFmpeg decoded 0 bytes of audio from '{audio_path}'.")

    return np.frombuffer(result.stdout, dtype=np.float32).copy()


# Silence-chopping defaults for dynamic short-form voiceover pacing
DEFAULT_MAX_SILENCE_SECONDS: float = 0.30
DEFAULT_SILENCE_PAD_BEFORE: float = 0.05
DEFAULT_SILENCE_PAD_AFTER: float = 0.06
DEFAULT_TAIL_PAD_SECONDS: float = 0.15
DEFAULT_CROSSFADE_MS: float = 8.0
TRIMMED_VOICEOVER_FILENAME: str = "voiceover_trimmed.m4a"


def _probe_audio_duration(audio_path: Path) -> Optional[float]:
    """Return exact audio duration in seconds via ffprobe, or None on failure."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        str(audio_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        payload = json.loads(proc.stdout)
        dur = float(payload.get("format", {}).get("duration", 0.0) or 0.0)
        return round(dur, 3) if dur > 0.0 else None
    except Exception:
        return None


def compute_speech_chunks(
    words: Sequence[WordTimestamp],
    total_duration: float,
    max_silence: float = DEFAULT_MAX_SILENCE_SECONDS,
    pad_before: float = DEFAULT_SILENCE_PAD_BEFORE,
    pad_after: float = DEFAULT_SILENCE_PAD_AFTER,
    tail_pad: float = DEFAULT_TAIL_PAD_SECONDS,
) -> List[Tuple[float, float]]:
    """Compute non-silent `(start, end)` speech intervals to keep from word timings.

    Chops leading dead air, trailing dead air, and any inter-word silence gap
    strictly longer than ``max_silence``, while preserving small natural breath
    padding (``pad_before`` / ``pad_after``) around each speech chunk so
    consonants and syllables are never clipped.
    """
    if not words or total_duration <= 0.0:
        return []

    ordered = sorted(words, key=lambda w: (w.start, w.end))
    raw_chunks: List[Tuple[float, float]] = []

    chunk_start = max(0.0, ordered[0].start - pad_before)
    chunk_end = min(total_duration, max(ordered[0].end, ordered[0].start))

    for word in ordered[1:]:
        w_start = max(0.0, word.start)
        w_end = min(total_duration, max(word.end, w_start))
        gap = w_start - chunk_end

        if gap > max_silence:
            close_at = min(total_duration, chunk_end + pad_after)
            next_start = max(0.0, w_start - pad_before)
            if next_start <= close_at + 0.02:
                # Padding bridges the gap; keep as one continuous chunk
                chunk_end = max(chunk_end, w_end)
            else:
                raw_chunks.append((round(chunk_start, 4), round(close_at, 4)))
                chunk_start = next_start
                chunk_end = w_end
        else:
            chunk_end = max(chunk_end, w_end)

    final_end = min(total_duration, chunk_end + tail_pad)
    if final_end > chunk_start:
        raw_chunks.append((round(chunk_start, 4), round(final_end, 4)))

    # Merge any overlapping or nearly touching chunks
    merged: List[Tuple[float, float]] = []
    for st, en in raw_chunks:
        if en <= st + 0.01:
            continue
        if merged and st <= merged[-1][1] + 0.02:
            merged[-1] = (merged[-1][0], max(merged[-1][1], en))
        else:
            merged.append((st, en))

    return merged


def _remap_timestamp(ts: float, chunks: Sequence[Tuple[float, float]]) -> float:
    """Map an original audio timestamp onto the concatenated speech-chunks timeline."""
    elapsed = 0.0
    for st, en in chunks:
        chunk_len = en - st
        if ts < st:
            return round(elapsed, 3)
        if ts <= en:
            return round(elapsed + (ts - st), 3)
        elapsed += chunk_len
    return round(elapsed, 3)


def chop_audio_silences(
    audio_path: Path,
    transcript: TranscriptResult,
    output_audio_path: Path,
    max_silence: float = DEFAULT_MAX_SILENCE_SECONDS,
    pad_before: float = DEFAULT_SILENCE_PAD_BEFORE,
    pad_after: float = DEFAULT_SILENCE_PAD_AFTER,
    tail_pad: float = DEFAULT_TAIL_PAD_SECONDS,
    fade_ms: float = DEFAULT_CROSSFADE_MS,
    silence_threshold: float = 0.6,
) -> Tuple[TranscriptResult, Path, float]:
    """Remove dead-air silences from the voiceover audio and remap transcript timestamps.

    Uses Whisper's word-level timestamps to identify active speech chunks, slices
    and concatenates them seamlessly via FFmpeg (with short micro-fades to avoid
    clicks/pops), and mathematically remaps every word and segment timestamp so
    subtitles and downstream editing stay frame-accurately synchronized.

    Args:
        audio_path: Original raw voiceover audio file.
        transcript: Unchopped ``TranscriptResult`` produced by Whisper.
        output_audio_path: Destination path for the tightened audio (e.g. ``voiceover_trimmed.m4a``).
        max_silence: Any inter-word pause strictly longer than this (seconds) is chopped.
        pad_before: Natural pre-speech breath padding kept before each chunk (seconds).
        pad_after: Natural post-speech tail padding kept after each chunk (seconds).
        tail_pad: Gentle fade tail kept after the final spoken word (seconds).
        fade_ms: Micro fade-in/fade-out at cut points in milliseconds (prevents clicks).
        silence_threshold: Threshold used to recompute remaining ``silence_gaps``.

    Returns:
        Tuple of ``(updated_transcript, active_audio_path, seconds_removed)``.
        If negligible silence (< 0.15s) would be removed, returns the original
        transcript and ``audio_path`` untouched with ``seconds_removed = 0.0``.
    """
    chunks = compute_speech_chunks(
        words=transcript.words,
        total_duration=transcript.duration,
        max_silence=max_silence,
        pad_before=pad_before,
        pad_after=pad_after,
        tail_pad=tail_pad,
    )
    if not chunks:
        return transcript, audio_path, 0.0

    kept_duration = sum(en - st for st, en in chunks)
    removed_seconds = max(0.0, transcript.duration - kept_duration)

    if removed_seconds < 0.15:
        logger.info(
            "Voiceover already tight (only %.2fs removable silence); keeping original '%s'.",
            removed_seconds,
            audio_path.name,
        )
        return transcript, audio_path, 0.0

    output_audio_path = Path(output_audio_path)
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)

    filter_lines: List[str] = []
    concat_inputs: List[str] = []
    base_fade_s = max(0.0, fade_ms / 1000.0)

    for idx, (st, en) in enumerate(chunks):
        chunk_dur = en - st
        fade_s = min(base_fade_s, chunk_dur / 4.0)
        chain = f"[0:a]atrim=start={st:.4f}:end={en:.4f},asetpts=PTS-STARTPTS"
        if fade_s >= 0.001:
            fade_out_st = max(0.0, chunk_dur - fade_s)
            chain += (
                f",afade=t=in:st=0:d={fade_s:.4f}"
                f",afade=t=out:st={fade_out_st:.4f}:d={fade_s:.4f}"
            )
        chain += f"[a{idx}]"
        filter_lines.append(chain)
        concat_inputs.append(f"[a{idx}]")

    filter_lines.append(
        f"{''.join(concat_inputs)}concat=n={len(chunks)}:v=0:a=1[aout]"
    )
    filter_graph = ";".join(filter_lines)

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-filter_complex",
        filter_graph,
        "-map",
        "[aout]",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(output_audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg silence chopping failed for '{audio_path}' "
            f"(exit {proc.returncode}): {proc.stderr.strip()}"
        )

    actual_duration = _probe_audio_duration(output_audio_path) or round(kept_duration, 3)

    def _remap_word(w: WordTimestamp) -> WordTimestamp:
        new_st = min(actual_duration, _remap_timestamp(w.start, chunks))
        new_en = min(actual_duration, max(new_st, _remap_timestamp(w.end, chunks)))
        return WordTimestamp(
            word=w.word,
            start=round(new_st, 3),
            end=round(new_en, 3),
            probability=w.probability,
        )

    remapped_segments: List[TranscriptSegment] = []
    remapped_words: List[WordTimestamp] = []

    for seg in transcript.segments:
        new_seg_words = [_remap_word(w) for w in seg.words]
        if new_seg_words:
            seg_st = new_seg_words[0].start
            seg_en = max(w.end for w in new_seg_words)
        else:
            seg_st = min(actual_duration, _remap_timestamp(seg.start, chunks))
            seg_en = min(actual_duration, max(seg_st, _remap_timestamp(seg.end, chunks)))

        remapped_segments.append(
            TranscriptSegment(
                id=seg.id,
                start=round(seg_st, 3),
                end=round(seg_en, 3),
                text=seg.text,
                words=new_seg_words,
            )
        )
        remapped_words.extend(new_seg_words)

    if not remapped_words and transcript.words:
        remapped_words = [_remap_word(w) for w in transcript.words]

    new_silence_gaps = detect_silence_gaps(
        words=remapped_words,
        total_duration=actual_duration,
        min_gap_seconds=silence_threshold,
    )

    updated_transcript = TranscriptResult(
        audio_file=output_audio_path.name,
        language=transcript.language,
        duration=actual_duration,
        full_text=transcript.full_text,
        segments=remapped_segments,
        words=remapped_words,
        silence_gaps=new_silence_gaps,
    )

    actual_removed = round(max(0.0, transcript.duration - actual_duration), 3)
    logger.info(
        "Chopped %.2fs of silence (%.2fs -> %.2fs across %d speech chunk(s)) -> %s",
        actual_removed,
        transcript.duration,
        actual_duration,
        len(chunks),
        output_audio_path.name,
    )
    return updated_transcript, output_audio_path, actual_removed


def transcribe_voiceover(
    audio_path: Path,
    output_dir: Path,
    model_size: str = "base",
    device: str = "auto",
    compute_type: str = "default",
    silence_threshold: float = 0.6,
    max_words_per_caption: int = 4,
    trim_silences: bool = False,
    max_silence: float = DEFAULT_MAX_SILENCE_SECONDS,
) -> Tuple[TranscriptResult, Path, Path]:
    """Transcribe a voiceover audio file locally using `faster-whisper`.

    Extracts segment-level and word-level timestamps, identifies silence gaps
    exceeding `silence_threshold`, writes `transcript.json` and `subtitles.srt`
    into `output_dir`, and returns all three outputs.

    Args:
        audio_path: Path to the input voiceover audio file (e.g., `.m4a`, `.mp3`).
        output_dir: Directory where `transcript.json` and `subtitles.srt` will be saved.
        model_size: Whisper model identifier (e.g., `"tiny"`, `"base"`, `"small"`, `"medium"`).
        device: Inference device passed to `WhisperModel` (`"auto"`, `"cpu"`, `"cuda"`).
        compute_type: CTranslate2 compute type (`"default"`, `"int8"`, `"float16"`, etc.).
        silence_threshold: Minimum silence gap duration in seconds (strictly greater than).
        max_words_per_caption: Maximum words per TikTok SRT caption cue.

    Returns:
        Tuple of `(transcript_result, transcript_json_path, subtitles_srt_path)`.

    Raises:
        FileNotFoundError: If `audio_path` does not exist.
        ValueError: If `audio_path` is not a file or numeric thresholds are invalid.
        ImportError: If `faster-whisper` is not installed.
        RuntimeError: If model loading or transcription fails.
    """
    audio_path = Path(audio_path)
    output_dir = Path(output_dir)

    if not audio_path.exists():
        raise FileNotFoundError(f"Voiceover audio file not found: {audio_path}")
    if not audio_path.is_file():
        raise ValueError(f"Voiceover audio path is not a file: {audio_path}")
    if silence_threshold < 0:
        raise ValueError(f"silence_threshold must be non-negative, got {silence_threshold}")
    if max_words_per_caption < 1:
        raise ValueError(f"max_words_per_caption must be >= 1, got {max_words_per_caption}")

    output_dir.mkdir(parents=True, exist_ok=True)

    WhisperModel = _import_whisper_model()

    logger.info(
        "Loading faster-whisper model '%s' (device=%s, compute_type=%s)",
        model_size,
        device,
        compute_type,
    )
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as exc:
        logger.exception("Failed to initialize WhisperModel '%s'", model_size)
        raise RuntimeError(f"Failed to initialize faster-whisper model '{model_size}': {exc}") from exc

    logger.info("Transcribing voiceover: %s", audio_path)
    try:
        try:
            raw_segments, info = model.transcribe(
                str(audio_path),
                word_timestamps=True,
                vad_filter=False,
            )
        except TypeError as exc:
            if "metadata_errors" not in str(exc):
                raise
            logger.warning(
                "PyAV decode_audio incompatibility detected (%s); decoding '%s' via FFmpeg.",
                exc,
                audio_path.name,
            )
            audio_array = _decode_audio_ffmpeg(audio_path, sample_rate=16000)
            raw_segments, info = model.transcribe(
                audio_array,
                word_timestamps=True,
                vad_filter=False,
            )

        segments: List[TranscriptSegment] = []
        all_words: List[WordTimestamp] = []

        for idx, seg in enumerate(raw_segments):
            raw_seg_id = getattr(seg, "id", None)
            seg_id = int(raw_seg_id) if raw_seg_id is not None else idx
            seg_start = round(max(0.0, float(getattr(seg, "start", 0.0))), 3)
            seg_end = round(max(seg_start, float(getattr(seg, "end", seg_start))), 3)
            seg_text = " ".join((getattr(seg, "text", "") or "").split())

            seg_words: List[WordTimestamp] = []
            for raw_word in getattr(seg, "words", None) or []:
                token = " ".join((getattr(raw_word, "word", "") or "").split())
                if not token:
                    continue
                w_start = round(max(0.0, float(getattr(raw_word, "start", seg_start))), 3)
                w_end = round(max(w_start, float(getattr(raw_word, "end", w_start))), 3)
                prob_raw = getattr(raw_word, "probability", None)
                prob = round(float(prob_raw), 4) if prob_raw is not None else None
                seg_words.append(
                    WordTimestamp(
                        word=token,
                        start=w_start,
                        end=w_end,
                        probability=prob,
                    )
                )

            segments.append(
                TranscriptSegment(
                    id=seg_id,
                    start=seg_start,
                    end=seg_end,
                    text=seg_text,
                    words=seg_words,
                )
            )
            all_words.extend(seg_words)
    except Exception as exc:
        logger.exception("Transcription failed for %s", audio_path)
        raise RuntimeError(f"Transcription failed for '{audio_path}': {exc}") from exc

    language = str(getattr(info, "language", None) or "unknown")
    info_duration = float(getattr(info, "duration", 0.0) or 0.0)
    if info_duration > 0.0:
        duration = round(info_duration, 3)
    else:
        max_end = 0.0
        if all_words:
            max_end = max(max_end, max(w.end for w in all_words))
        if segments:
            max_end = max(max_end, max(s.end for s in segments))
        duration = round(max_end, 3)

    full_text = " ".join(seg.text for seg in segments if seg.text).strip()
    silence_gaps = detect_silence_gaps(
        words=all_words,
        total_duration=duration,
        min_gap_seconds=silence_threshold,
    )

    transcript = TranscriptResult(
        audio_file=audio_path.name,
        language=language,
        duration=duration,
        full_text=full_text,
        segments=segments,
        words=all_words,
        silence_gaps=silence_gaps,
    )

    if trim_silences:
        trimmed_audio_path = output_dir / TRIMMED_VOICEOVER_FILENAME
        transcript, _, _ = chop_audio_silences(
            audio_path=audio_path,
            transcript=transcript,
            output_audio_path=trimmed_audio_path,
            max_silence=max_silence,
            silence_threshold=silence_threshold,
        )

    transcript_json_path = output_dir / "transcript.json"
    transcript_json_path.write_text(
        transcript.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Saved transcript JSON to %s (audio=%s, language=%s, duration=%.3fs, words=%d, silence_gaps=%d)",
        transcript_json_path,
        transcript.audio_file,
        transcript.language,
        transcript.duration,
        len(transcript.words),
        len(transcript.silence_gaps),
    )

    subtitles_srt_path = generate_srt(
        transcript=transcript,
        srt_path=output_dir / "subtitles.srt",
        max_words_per_line=max_words_per_caption,
        uppercase=True,
    )

    return transcript, transcript_json_path, subtitles_srt_path
