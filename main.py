"""CLI entrypoint and end-to-end orchestrator for TikTok Auto-Editor."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at import time
    load_dotenv = None  # type: ignore[assignment]

import director
import editor
import sound_editor
import transcriber
import validator
from schemas import QAReport, Timeline, TranscriptResult

logger = logging.getLogger("tiktok_auto_editor")

DEFAULT_DAYS_DIR = Path("days")
VOICEOVER_EXTENSIONS = {".m4a", ".mp3"}
PREFERRED_VOICEOVER_KEYWORDS = ("voice", "voiceover", "audio", "narration", "locucion", "off")


def resolve_day_dir(day_dir: Union[Path, str]) -> Path:
    """Resolve a day directory path, checking ``days/<day_dir>`` if a shorthand name is passed."""
    candidate = Path(day_dir)
    if candidate.exists():
        return candidate.resolve()
    if not candidate.is_absolute() and len(candidate.parts) == 1:
        nested = DEFAULT_DAYS_DIR / candidate
        if nested.exists():
            return nested.resolve()
    return candidate.resolve()


def configure_logging(verbose: bool = False) -> None:
    """Configure structured root logging for CLI execution."""
    env_level = os.getenv("LOG_LEVEL", "INFO").upper()
    default_level = getattr(logging, env_level, logging.INFO)
    level = logging.DEBUG if verbose else default_level
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def discover_voiceover(day_dir: Path) -> Path:
    """Auto-discover the voiceover audio file (.m4a or .mp3) inside ``day_dir``."""
    if not day_dir.exists() or not day_dir.is_dir():
        raise FileNotFoundError(f"Day directory does not exist or is not a directory: {day_dir}")

    candidates: List[Path] = sorted(
        (
            entry
            for entry in day_dir.iterdir()
            if entry.is_file()
            and not entry.name.startswith(".")
            and entry.suffix.lower() in VOICEOVER_EXTENSIONS
            and not entry.stem.lower().endswith(("_trimmed", "_mastered"))
        ),
        key=lambda p: p.name.lower(),
    )

    if not candidates:
        raise FileNotFoundError(
            f"No voiceover audio file (.m4a or .mp3) found in {day_dir}"
        )

    if len(candidates) > 1:
        preferred = [
            p
            for p in candidates
            if any(keyword in p.stem.lower() for keyword in PREFERRED_VOICEOVER_KEYWORDS)
        ]
        chosen = preferred[0] if preferred else candidates[0]
        logger.warning(
            "Multiple audio files found in %s (%s); selecting %s",
            day_dir,
            ", ".join(p.name for p in candidates),
            chosen.name,
        )
        return chosen

    return candidates[0]


def _format_fallback_fix_instructions(qa_report: QAReport) -> str:
    """Build actionable fix instructions from QA issues when explicit instructions are empty."""
    if qa_report.issues:
        lines: List[str] = [
            "Fix the following QA issues detected in the previous render:"
        ]
        for issue in qa_report.issues:
            ts = f" at {issue.timestamp}" if issue.timestamp else ""
            fix = f" Suggested fix: {issue.suggested_fix}" if issue.suggested_fix else ""
            lines.append(
                f"- [{issue.severity.upper()}][{issue.category}]{ts}: {issue.description}{fix}"
            )
        return "\n".join(lines)
    return (
        "The previous render failed QA validation. Review clip duration alignment, "
        "framing, pacing, audio loudness, and subtitle readability."
    )


def _load_existing_transcription(
    day_dir: Path,
) -> Optional[Tuple[TranscriptResult, Path, Path]]:
    """Load existing transcript.json and subtitles.srt if both are present."""
    transcript_json_path = day_dir / "transcript.json"
    subtitles_srt_path = day_dir / "subtitles.srt"

    if not (transcript_json_path.is_file() and subtitles_srt_path.is_file()):
        return None

    raw_json = transcript_json_path.read_text(encoding="utf-8")
    transcript = TranscriptResult.model_validate_json(raw_json)
    return transcript, transcript_json_path, subtitles_srt_path


def run_pipeline(
    day_dir: Union[Path, str],
    model: str = "gemini-3.5-flash-lite",
    qa_model: str = "gemini-3.5-flash-lite",
    whisper_model: str = "base",
    max_retries: int = 2,
    skip_multimodal_qa: bool = False,
    skip_transcription: bool = False,
    trim_silences: bool = True,
    max_silence: float = 0.30,
    sound_preset: sound_editor.SoundPreset = "podcast",
    skip_sound_editor: bool = False,
) -> QAReport:
    """Run the 4-stage TikTok Auto-Editor pipeline with QA self-healing retries.

    Args:
        day_dir: Directory containing raw daily clips and a voiceover (.m4a/.mp3).
        model: Gemini model name for the Director Agent.
        qa_model: Gemini model name for Multimodal QA Validation.
        whisper_model: faster-whisper model size (e.g. ``base``, ``small``, ``medium``).
        max_retries: Number of retry attempts after the initial render if QA fails.
        skip_multimodal_qa: If True, run only Layer A programmatic FFprobe/FFmpeg QA.
        skip_transcription: If True, reuse existing ``transcript.json`` and ``subtitles.srt``
            in ``day_dir`` when both files exist.

    Returns:
        The final :class:`QAReport` produced by the last attempt.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")

    day_path = resolve_day_dir(day_dir)
    voiceover_path = discover_voiceover(day_path)
    logger.info("Starting pipeline for %s (voiceover: %s)", day_path, voiceover_path.name)

    # Stage 1: Transcription & SRT generation
    transcript: TranscriptResult
    transcript_json_path: Path
    subtitles_srt_path: Path

    reused = _load_existing_transcription(day_path) if skip_transcription else None
    if reused is not None:
        transcript, transcript_json_path, subtitles_srt_path = reused
        logger.info(
            "Stage 1 skipped: reusing existing %s and %s (duration=%.2fs)",
            transcript_json_path.name,
            subtitles_srt_path.name,
            transcript.duration,
        )
    else:
        if skip_transcription:
            logger.warning(
                "--skip-transcription requested, but transcript.json or subtitles.srt is missing; "
                "running Stage 1 transcription."
            )
        logger.info(
            "Stage 1: Transcribing voiceover with faster-whisper (%s, trim_silences=%s, max_silence=%.2fs)...",
            whisper_model,
            trim_silences,
            max_silence,
        )
        transcript, transcript_json_path, subtitles_srt_path = transcriber.transcribe_voiceover(
            audio_path=voiceover_path,
            output_dir=day_path,
            model_size=whisper_model,
            trim_silences=trim_silences,
            max_silence=max_silence,
        )
        logger.info(
            "Stage 1 complete: %s, %s (duration=%.2fs, words=%d, silence_gaps=%d)",
            transcript_json_path.name,
            subtitles_srt_path.name,
            transcript.duration,
            len(transcript.words),
            len(transcript.silence_gaps),
        )

    # Stage 1.5: Sound Editor (studio vocal cleanup, EQ, compression & EBU R128 mastering)
    if not skip_sound_editor:
        active_vo_path = day_path / Path(transcript.audio_file).name
        if not active_vo_path.is_file():
            active_vo_path = voiceover_path

        already_mastered = (
            skip_transcription
            and active_vo_path.name == sound_editor.MASTERED_VOICEOVER_FILENAME
            and active_vo_path.is_file()
        )
        if already_mastered:
            logger.info(
                "Stage 1.5 (Sound Editor) skipped: reusing existing %s",
                active_vo_path.name,
            )
        else:
            logger.info(
                "Stage 1.5 (Sound Editor): Mastering '%s' with '%s' preset...",
                active_vo_path.name,
                sound_preset,
            )
            mastered_path, sound_report = sound_editor.master_voiceover(
                audio_path=active_vo_path,
                output_dir=day_path,
                preset=sound_preset,
            )
            updated_duration = (
                sound_report.after.duration
                if sound_report.after.duration > 0.0
                else transcript.duration
            )
            transcript = transcript.model_copy(
                update={
                    "audio_file": mastered_path.name,
                    "duration": round(updated_duration, 3),
                }
            )
            transcript_json_path.write_text(
                transcript.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            logger.info(
                "Stage 1.5 (Sound Editor) complete: %s (duration=%.2fs)",
                mastered_path.name,
                transcript.duration,
            )

    # Stage 2a: Discover raw video clips
    logger.info("Stage 2: Discovering raw video clips in %s...", day_path)
    clips = director.discover_clips(day_path)
    if not clips:
        raise FileNotFoundError(f"No usable raw video clips found in {day_path}")
    logger.info("Discovered %d raw clip(s): %s", len(clips), ", ".join(c.filename for c in clips))

    timeline_path = day_path / "timeline.json"
    output_video_path = day_path / "output.mp4"
    qa_report_path = day_path / "qa_report.json"

    fix_instructions: Optional[str] = None
    previous_timeline: Optional[Timeline] = None
    qa_report: Optional[QAReport] = None

    total_attempts = max_retries + 1
    for attempt in range(1, total_attempts + 1):
        logger.info("=== Pipeline Attempt %d/%d ===", attempt, total_attempts)

        # Stage 2b: Director Agent generates timeline.json
        logger.info(
            "Stage 2: Generating timeline with %s (retry=%s)...",
            model,
            bool(fix_instructions),
        )
        timeline = director.generate_timeline(
            transcript=transcript,
            clips=clips,
            output_path=timeline_path,
            model=model,
            fix_instructions=fix_instructions,
            previous_timeline=previous_timeline,
        )
        logger.info(
            "Timeline generated: %d segment(s), total_duration=%.2fs (voiceover=%.2fs)",
            len(timeline.segments),
            timeline.total_duration,
            timeline.voiceover_duration,
        )

        # Stage 3: Deterministic Render Engine renders output.mp4
        logger.info(
            "Stage 3: Rendering video to %s (%dx%d @ %dfps)...",
            output_video_path.name,
            timeline.target_width,
            timeline.target_height,
            timeline.target_fps,
        )
        editor.render_video(
            timeline=timeline,
            day_dir=day_path,
            subtitles_path=subtitles_srt_path,
            output_path=output_video_path,
            fps=timeline.target_fps,
        )

        # Stage 4: Video QA Validator
        logger.info(
            "Stage 4: Validating %s (multimodal=%s, qa_model=%s)...",
            output_video_path.name,
            not skip_multimodal_qa,
            qa_model,
        )
        qa_report = validator.validate_video(
            video_path=output_video_path,
            timeline=timeline,
            transcript=transcript,
            report_path=qa_report_path,
            attempt=attempt,
            model=qa_model,
            run_multimodal=not skip_multimodal_qa,
        )

        # Always guarantee human-readable qa_report.json exists alongside output.mp4
        qa_report_path.write_text(
            qa_report.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

        logger.info(
            "QA Attempt %d/%d result: passed=%s, score=%d/100, issues=%d",
            attempt,
            total_attempts,
            qa_report.passed,
            qa_report.score,
            len(qa_report.issues),
        )

        if qa_report.passed:
            logger.info("Pipeline succeeded on attempt %d! Output: %s", attempt, output_video_path)
            return qa_report

        fix_instructions = (
            qa_report.fix_instructions.strip()
            if qa_report.fix_instructions and qa_report.fix_instructions.strip()
            else _format_fallback_fix_instructions(qa_report)
        )
        previous_timeline = timeline

        if attempt < total_attempts:
            logger.warning(
                "QA failed on attempt %d/%d. Retrying Director Agent with QA fix instructions...",
                attempt,
                total_attempts,
            )
        else:
            logger.error(
                "QA failed after exhausting all %d attempt(s). See %s for full details.",
                total_attempts,
                qa_report_path,
            )

    assert qa_report is not None  # loop always runs at least once since max_retries >= 0
    return qa_report


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Automated 4-stage TikTok/Reels video editing pipeline.",
    )
    parser.add_argument(
        "day_dir",
        type=Path,
        help="Path to the daily media folder (e.g. days/day-01, or shorthand day-01 inside days/).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("DIRECTOR_MODEL", "gemini-3.5-flash-lite"),
        help="Gemini model for the Director Agent (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--qa-model",
        default=os.getenv("QA_MODEL", "gemini-3.5-flash-lite"),
        help="Gemini model for Multimodal QA validation (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--whisper-model",
        default=os.getenv("WHISPER_MODEL", "base"),
        help="faster-whisper model size for local transcription (default: base).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum QA self-healing retries after the initial attempt (default: 2).",
    )
    parser.add_argument(
        "--skip-multimodal-qa",
        action="store_true",
        help="Skip Gemini multimodal QA audit and run only programmatic FFprobe/FFmpeg checks.",
    )
    parser.add_argument(
        "--skip-transcription",
        action="store_true",
        help="Reuse existing transcript.json and subtitles.srt in day_dir if present.",
    )
    parser.add_argument(
        "--keep-silences",
        action="store_true",
        help="Disable automatic voiceover silence chopping (keep original raw audio pauses).",
    )
    parser.add_argument(
        "--max-silence",
        type=float,
        default=0.30,
        help="Maximum allowed pause in seconds before chopping dead air from voiceover (default: 0.30).",
    )
    parser.add_argument(
        "--sound-preset",
        choices=("podcast", "broadcast", "cinematic", "natural"),
        default=os.getenv("SOUND_PRESET", "podcast"),
        help="Sound Editor vocal mastering preset (default: podcast).",
    )
    parser.add_argument(
        "--skip-sound-editor",
        action="store_true",
        help="Bypass the Sound Editor stage (skip noise reduction, EQ, compression, and vocal mastering).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning process exit code (0 on QA pass, 1 on failure)."""
    if load_dotenv is not None:
        load_dotenv()

    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose)

    try:
        qa_report = run_pipeline(
            day_dir=args.day_dir,
            model=args.model,
            qa_model=args.qa_model,
            whisper_model=args.whisper_model,
            max_retries=args.max_retries,
            skip_multimodal_qa=args.skip_multimodal_qa,
            skip_transcription=args.skip_transcription,
            trim_silences=not args.keep_silences,
            max_silence=args.max_silence,
            sound_preset=args.sound_preset,
            skip_sound_editor=args.skip_sound_editor,
        )
    except Exception as exc:
        logger.error("Pipeline aborted due to error: %s", exc, exc_info=args.verbose)
        return 1

    return 0 if qa_report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
