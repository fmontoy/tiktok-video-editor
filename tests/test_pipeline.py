"""Comprehensive test suite for the TikTok Auto-Editor 4-stage pipeline.

Compatible with both ``pytest`` and standard-library ``unittest`` discovery:
    python -m unittest discover -s tests -v
    pytest -v
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import types as py_types
import unittest
from pathlib import Path
from typing import Any, List, Optional, Tuple
from unittest import mock

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ValidationError

import director
import editor
import main as pipeline_main
import schemas
import sound_editor
import transcriber
import validator


def _run_ffmpeg(args: List[str]) -> None:
    """Run an ffmpeg command to generate synthetic test fixtures."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Synthetic fixture ffmpeg failed: {proc.stderr.strip()}")


def _make_synthetic_video(
    dest: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    duration: float = 3.0,
    video_source: str = "testsrc2",
    audio_mode: str = "tone",
    audio_volume: str = "0.5",
) -> Path:
    """Create a real synthetic H.264/AAC MP4 using local FFmpeg."""
    if video_source == "black":
        v_input = f"color=c=black:s={width}x{height}:r={fps}:d={duration}"
    else:
        v_input = f"testsrc2=size={width}x{height}:rate={fps}:duration={duration}"

    args: List[str] = ["-f", "lavfi", "-i", v_input]

    if audio_mode == "tone":
        args.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=48000:duration={duration}",
                "-af",
                f"volume={audio_volume}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                str(dest),
            ]
        )
    elif audio_mode == "silent":
        args.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=channel_layout=stereo:sample_rate=48000",
                "-t",
                str(duration),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                str(dest),
            ]
        )
    elif audio_mode == "none":
        args.extend(
            [
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(dest),
            ]
        )
    else:
        raise ValueError(f"Unsupported audio_mode: {audio_mode}")

    _run_ffmpeg(args)
    return dest


def _sample_transcript(duration: float = 10.0) -> schemas.TranscriptResult:
    """Build a reusable TranscriptResult fixture for unit tests."""
    words = [
        schemas.WordTimestamp(word="Today", start=0.2, end=0.5, probability=0.98),
        schemas.WordTimestamp(word="I", start=0.55, end=0.65, probability=0.99),
        schemas.WordTimestamp(word="played", start=0.7, end=1.0, probability=0.97),
        schemas.WordTimestamp(word="Chopin", start=1.05, end=1.5, probability=0.95),
        schemas.WordTimestamp(word="piano!", start=1.55, end=2.0, probability=0.96),
        schemas.WordTimestamp(word="Then", start=3.2, end=3.5, probability=0.99),
        schemas.WordTimestamp(word="I", start=3.55, end=3.65, probability=0.99),
        schemas.WordTimestamp(word="studied", start=3.7, end=4.2, probability=0.98),
        schemas.WordTimestamp(word="hard.", start=4.25, end=4.7, probability=0.98),
    ]
    segments = [
        schemas.TranscriptSegment(
            id=0,
            start=0.2,
            end=2.0,
            text="Today I played Chopin piano!",
            words=words[:5],
        ),
        schemas.TranscriptSegment(
            id=1,
            start=3.2,
            end=4.7,
            text="Then I studied hard.",
            words=words[5:],
        ),
    ]
    gaps = transcriber.detect_silence_gaps(words, total_duration=duration, min_gap_seconds=0.6)
    return schemas.TranscriptResult(
        audio_file="voiceover.m4a",
        language="en",
        duration=duration,
        full_text="Today I played Chopin piano! Then I studied hard.",
        segments=segments,
        words=words,
        silence_gaps=gaps,
    )


def _sample_clips() -> List[schemas.ClipMetadata]:
    """Build a reusable list of ClipMetadata fixtures."""
    return [
        schemas.ClipMetadata(
            filename="piano.MP4",
            filepath="/tmp/piano.MP4",
            duration=8.0,
            width=1920,
            height=1080,
            fps=30.0,
            has_audio=True,
            description="Hands playing Chopin on an upright piano",
        ),
        schemas.ClipMetadata(
            filename="study.MP4",
            filepath="/tmp/study.MP4",
            duration=6.0,
            width=1080,
            height=1920,
            fps=30.0,
            has_audio=True,
            description="Desk setup with notebook and coffee",
        ),
    ]


class TestSchemas(unittest.TestCase):
    """Tests for Pydantic v2 models in schemas.py."""

    def test_clip_segment_output_duration_and_validators(self) -> None:
        seg = schemas.ClipSegment(
            clip_filename="piano.MP4",
            start=1.0,
            end=4.5,
            speed=0.7,
            ambient_volume=0.14,
            reason="Chopin reveal slow-mo",
        )
        self.assertAlmostEqual(seg.output_duration, 5.0, places=5)

        with self.assertRaises(ValidationError):
            schemas.ClipSegment(clip_filename="piano.MP4", start=3.0, end=3.0)

        with self.assertRaises(ValidationError):
            schemas.ClipSegment(clip_filename="piano.MP4", start=4.0, end=2.0)

        with self.assertRaises(ValidationError):
            schemas.ClipSegment(clip_filename="piano.MP4", start=-0.5, end=2.0)

        with self.assertRaises(ValidationError):
            schemas.ClipSegment(clip_filename="piano.MP4", start=0.0, end=2.0, speed=0.1)

        with self.assertRaises(ValidationError):
            schemas.ClipSegment(clip_filename="piano.MP4", start=0.0, end=2.0, speed=5.0)

        with self.assertRaises(ValidationError):
            schemas.ClipSegment(
                clip_filename="piano.MP4", start=0.0, end=2.0, ambient_volume=1.5
            )

    def test_timeline_total_duration_and_defaults(self) -> None:
        tl = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=10.0,
            segments=[
                schemas.ClipSegment(clip_filename="piano.MP4", start=0.0, end=4.0, speed=1.0),
                schemas.ClipSegment(clip_filename="study.MP4", start=0.0, end=3.0, speed=0.5),
            ],
        )
        self.assertEqual(tl.target_width, 1080)
        self.assertEqual(tl.target_height, 1920)
        self.assertEqual(tl.target_fps, 30)
        self.assertEqual(tl.voiceover_volume, 1.0)
        self.assertAlmostEqual(tl.total_duration, 10.0, places=5)

        with self.assertRaises(ValidationError):
            schemas.Timeline(voiceover_file="v.m4a", voiceover_duration=0.0, segments=[])

    def test_qa_report_schema_and_roundtrip(self) -> None:
        issue = schemas.QAIssue(
            category="subtitles",
            severity="warning",
            timestamp="00:02-00:04",
            description="Caption slightly close to right icon zone",
            suggested_fix="Keep captions within 84% horizontal width.",
        )
        prog = schemas.ProgrammaticQAResult(
            passed=True,
            file_exists=True,
            video_codec="h264",
            audio_codec="aac",
            width=1080,
            height=1920,
            fps=30.0,
            duration=10.0,
            duration_delta=0.02,
            audio_mean_db=-14.2,
            audio_max_db=-1.6,
        )
        mm = schemas.MultimodalQAResult(
            passed=True,
            score=92,
            issues=[issue],
            fix_instructions="",
        )
        report = schemas.QAReport(
            passed=True,
            score=92,
            attempt=1,
            programmatic=prog,
            multimodal=mm,
            issues=[issue],
            fix_instructions="",
        )
        restored = schemas.QAReport.model_validate_json(report.model_dump_json())
        self.assertEqual(restored, report)

        with self.assertRaises(ValidationError):
            schemas.QAIssue(
                category="invalid_category",  # type: ignore[arg-type]
                severity="critical",
                description="Bad category",
            )

        with self.assertRaises(ValidationError):
            schemas.MultimodalQAResult(passed=True, score=120)


class TestTranscriber(unittest.TestCase):
    """Tests for Stage 1 (transcriber.py)."""

    def test_detect_silence_gaps_leading_interword_trailing_and_threshold(self) -> None:
        words = [
            schemas.WordTimestamp(word="Hello", start=0.8, end=1.2),   # leading 0.8s (>0.6)
            schemas.WordTimestamp(word="world", start=1.8, end=2.1),   # exact 0.6s (NOT >0.6)
            schemas.WordTimestamp(word="again", start=3.0, end=3.4),   # inter-word 0.9s (>0.6)
        ]
        gaps = transcriber.detect_silence_gaps(words, total_duration=4.5, min_gap_seconds=0.6)
        self.assertEqual(len(gaps), 3)
        self.assertEqual((gaps[0].start, gaps[0].end, gaps[0].duration), (0.0, 0.8, 0.8))
        self.assertEqual((gaps[1].start, gaps[1].end, gaps[1].duration), (2.1, 3.0, 0.9))
        self.assertEqual((gaps[2].start, gaps[2].end, gaps[2].duration), (3.4, 4.5, 1.1))

        empty_gaps = transcriber.detect_silence_gaps([], total_duration=1.5, min_gap_seconds=0.6)
        self.assertEqual(len(empty_gaps), 1)
        self.assertEqual(empty_gaps[0].duration, 1.5)

    def test_generate_srt_uppercase_word_limits_and_monotonic_timestamps(self) -> None:
        words = [
            schemas.WordTimestamp(word="one", start=0.0, end=0.2),
            schemas.WordTimestamp(word="two", start=0.22, end=0.4),
            schemas.WordTimestamp(word="three", start=0.42, end=0.6),
            schemas.WordTimestamp(word="four", start=0.62, end=0.8),
            schemas.WordTimestamp(word="five!", start=0.82, end=1.0),
            schemas.WordTimestamp(word="pause", start=1.6, end=1.8),  # >0.45s pause
            schemas.WordTimestamp(word="break", start=1.82, end=2.0),
        ]
        transcript = schemas.TranscriptResult(
            audio_file="vo.m4a",
            language="en",
            duration=2.5,
            full_text="one two three four five! pause break",
            segments=[],
            words=words,
            silence_gaps=[],
        )

        with tempfile.TemporaryDirectory() as tmp:
            srt_path = Path(tmp) / "subtitles.srt"
            written = transcriber.generate_srt(
                transcript, srt_path, max_words_per_line=4, uppercase=True
            )
            self.assertEqual(written, srt_path)
            content = srt_path.read_text(encoding="utf-8")

        ts_pattern = re.compile(
            r"^\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}$"
        )
        blocks = [b.strip().splitlines() for b in content.strip().split("\n\n")]
        self.assertEqual(len(blocks), 3)

        prev_end = 0.0
        for idx, lines in enumerate(blocks, start=1):
            self.assertEqual(lines[0], str(idx))
            self.assertRegex(lines[1], ts_pattern)
            text = lines[2]
            self.assertEqual(text, text.upper())
            self.assertLessEqual(len(text.split()), 4)
            # Parse timestamps to verify monotonic non-overlapping & >=0.15s
            start_s, end_s = lines[1].split(" --> ")
            def _to_sec(ts: str) -> float:
                h, m, rest = ts.split(":")
                s, ms = rest.split(",")
                return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
            st, en = _to_sec(start_s), _to_sec(end_s)
            self.assertGreaterEqual(st, prev_end)
            self.assertGreaterEqual(round(en - st, 3), 0.15)
            prev_end = en

        self.assertEqual(blocks[0][2], "ONE TWO THREE FOUR")
        self.assertEqual(blocks[1][2], "FIVE!")
        self.assertEqual(blocks[2][2], "PAUSE BREAK")

    def test_generate_srt_segment_fallback_when_words_empty(self) -> None:
        transcript = schemas.TranscriptResult(
            audio_file="vo.m4a",
            language="en",
            duration=3.0,
            full_text="This is a fallback test caption line",
            segments=[
                schemas.TranscriptSegment(
                    id=0,
                    start=0.0,
                    end=3.0,
                    text="This is a fallback test caption line",
                    words=[],
                )
            ],
            words=[],
            silence_gaps=[],
        )
        with tempfile.TemporaryDirectory() as tmp:
            srt_path = Path(tmp) / "fallback.srt"
            transcriber.generate_srt(transcript, srt_path, max_words_per_line=4, uppercase=True)
            cues = editor.parse_srt(srt_path)
            self.assertEqual(len(cues), 2)
            self.assertEqual(cues[0][2], "THIS IS A FALLBACK")
            self.assertEqual(cues[1][2], "TEST CAPTION LINE")

    def test_transcribe_voiceover_mocked_whisper(self) -> None:
        fake_word_1 = py_types.SimpleNamespace(word=" Hello", start=0.1, end=0.5, probability=0.95)
        fake_word_2 = py_types.SimpleNamespace(word=" world.", start=1.5, end=2.0, probability=0.99)
        fake_seg = py_types.SimpleNamespace(
            id=0,
            start=0.1,
            end=2.0,
            text=" Hello world.",
            words=[fake_word_1, fake_word_2],
        )
        fake_info = py_types.SimpleNamespace(language="en", duration=3.0)

        fake_model_instance = mock.MagicMock()
        fake_model_instance.transcribe.return_value = (iter([fake_seg]), fake_info)
        fake_whisper_cls = mock.MagicMock(return_value=fake_model_instance)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            audio = tmp_path / "voiceover.m4a"
            audio.write_bytes(b"fake-audio")

            with mock.patch.object(
                transcriber, "_import_whisper_model", return_value=fake_whisper_cls
            ):
                result, json_path, srt_path = transcriber.transcribe_voiceover(
                    audio_path=audio,
                    output_dir=tmp_path,
                    model_size="base",
                )

            fake_model_instance.transcribe.assert_called_once_with(
                str(audio),
                word_timestamps=True,
                vad_filter=False,
            )
            self.assertTrue(json_path.is_file())
            self.assertTrue(srt_path.is_file())
            self.assertEqual(result.language, "en")
            self.assertEqual(len(result.words), 2)
            self.assertEqual(len(result.silence_gaps), 2)  # 0.5->1.5 (1.0s) & 2.0->3.0 (1.0s)

            with self.assertRaises(FileNotFoundError):
                transcriber.transcribe_voiceover(tmp_path / "missing.m4a", tmp_path)

    def test_chop_audio_silences_real_ffmpeg_and_timestamp_remapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            day_dir = Path(tmp)
            raw_audio = day_dir / "Day-1.m4a"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=48000:duration=5.0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    str(raw_audio),
                ],
                check=True,
                capture_output=True,
            )

            words = [
                schemas.WordTimestamp(word="First", start=0.80, end=1.10),
                schemas.WordTimestamp(word="beat.", start=1.12, end=1.40),
                schemas.WordTimestamp(word="Second", start=3.00, end=3.30),
                schemas.WordTimestamp(word="beat.", start=3.32, end=3.60),
            ]
            transcript = schemas.TranscriptResult(
                audio_file=raw_audio.name,
                language="en",
                duration=5.0,
                full_text="First beat. Second beat.",
                segments=[
                    schemas.TranscriptSegment(
                        id=0, start=0.80, end=1.40, text="First beat.", words=words[:2]
                    ),
                    schemas.TranscriptSegment(
                        id=1, start=3.00, end=3.60, text="Second beat.", words=words[2:]
                    ),
                ],
                words=words,
                silence_gaps=transcriber.detect_silence_gaps(words, 5.0, 0.6),
            )

            trimmed_path = day_dir / transcriber.TRIMMED_VOICEOVER_FILENAME
            updated, active_path, removed = transcriber.chop_audio_silences(
                audio_path=raw_audio,
                transcript=transcript,
                output_audio_path=trimmed_path,
                max_silence=0.30,
            )

            self.assertEqual(active_path, trimmed_path)
            self.assertTrue(trimmed_path.is_file())
            self.assertEqual(updated.audio_file, trimmed_path.name)
            self.assertGreater(removed, 3.0)
            self.assertLess(updated.duration, 2.0)
            self.assertEqual(len(updated.words), 4)
            # First word should now start right near 0.05s (leading dead air chopped)
            self.assertLess(updated.words[0].start, 0.15)
            # Inter-word pause between beat 1 and beat 2 should now be tight (~0.11s)
            new_gap = updated.words[2].start - updated.words[1].end
            self.assertLess(new_gap, 0.25)
            self.assertEqual(len(updated.silence_gaps), 0)
            # Re-running discover_voiceover must ignore voiceover_trimmed.m4a
            self.assertEqual(pipeline_main.discover_voiceover(day_dir), raw_audio)


class TestDirector(unittest.TestCase):
    """Tests for Stage 2 (director.py)."""

    def test_probe_and_discover_clips_real_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            day_dir = Path(tmp)
            piano = _make_synthetic_video(
                day_dir / "piano.MP4", width=1280, height=720, fps=30, duration=2.5, audio_mode="tone"
            )
            _make_synthetic_video(
                day_dir / "study_desk.mov", width=720, height=1280, fps=30, duration=2.0, audio_mode="none"
            )
            # Rendered/temp files that MUST be excluded
            _make_synthetic_video(
                day_dir / "output.mp4", width=320, height=240, fps=30, duration=1.0, audio_mode="none"
            )
            _make_synthetic_video(
                day_dir / "output_v1.mp4", width=320, height=240, fps=30, duration=1.0, audio_mode="none"
            )
            _make_synthetic_video(
                day_dir / "temp_render.mp4", width=320, height=240, fps=30, duration=1.0, audio_mode="none"
            )
            (day_dir / "clips.json").write_text(
                json.dumps({"piano.MP4": "Close-up of hands playing Chopin"}),
                encoding="utf-8",
            )

            probed = director.probe_video_clip(piano)
            self.assertEqual(probed.filename, "piano.MP4")
            self.assertEqual(probed.width, 1280)
            self.assertEqual(probed.height, 720)
            self.assertAlmostEqual(probed.fps, 30.0, delta=0.5)
            self.assertAlmostEqual(probed.duration, 2.5, delta=0.15)
            self.assertTrue(probed.has_audio)

            clips = director.discover_clips(day_dir)
            self.assertEqual([c.filename for c in clips], ["piano.MP4", "study_desk.mov"])
            self.assertEqual(clips[0].description, "Close-up of hands playing Chopin")
            self.assertEqual(clips[1].description, "study desk")
            self.assertFalse(clips[1].has_audio)

            with self.assertRaises(RuntimeError):
                director.probe_video_clip(day_dir / "does_not_exist.mp4")

    def test_prompts_enforce_editorial_rules_and_retry_feedback(self) -> None:
        sys_prompt = director.build_system_prompt()
        for expected_snippet in (
            "0:00 - 0:04",
            "12 seconds",
            "0.7x",
            "1.0x",
            "1.5s-2.0s",
            "0.12 - 0.15",
            "0.0",
            "± 0.2s",
        ):
            self.assertIn(expected_snippet, sys_prompt)

        transcript = _sample_transcript(duration=10.0)
        clips = _sample_clips()
        prev_tl = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=10.0,
            segments=[
                schemas.ClipSegment(clip_filename="piano.MP4", start=0.0, end=5.0),
                schemas.ClipSegment(clip_filename="study.MP4", start=0.0, end=5.0),
            ],
        )
        user_prompt = director.build_user_prompt(
            transcript=transcript,
            clips=clips,
            fix_instructions="Swap clip at 00:05 to study.MP4 and fix duration.",
            previous_timeline=prev_tl,
        )
        self.assertIn("Swap clip at 00:05 to study.MP4", user_prompt)
        self.assertIn("piano.MP4", user_prompt)
        self.assertIn("Previous Timeline JSON", user_prompt)

    def test_validate_and_normalize_timeline_clamping_and_duration(self) -> None:
        clips = _sample_clips()  # piano=8.0s, study=6.0s

        # 1. Out-of-bounds end + case-insensitive clip name + wrong voiceover_volume + too long
        tl_long = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=6.0,
            voiceover_volume=0.5,
            segments=[
                schemas.ClipSegment(clip_filename="PIANO.mp4", start=0.0, end=12.0, speed=1.0),
                schemas.ClipSegment(clip_filename="study.MP4", start=0.0, end=5.0, speed=1.0),
            ],
        )
        norm_long = director.validate_and_normalize_timeline(
            tl_long, clips, target_duration=6.0, tolerance=0.2
        )
        self.assertEqual(norm_long.voiceover_volume, 1.0)
        self.assertEqual(norm_long.segments[0].clip_filename, "piano.MP4")
        self.assertLessEqual(abs(norm_long.total_duration - 6.0), 0.2)
        for seg in norm_long.segments:
            clip = next(c for c in clips if c.filename == seg.clip_filename)
            self.assertGreaterEqual(seg.start, 0.0)
            self.assertLessEqual(seg.end, clip.duration)
            self.assertGreater(seg.end, seg.start)

        # 2. Too short -> extended/appended within clip bounds
        tl_short = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=15.0,
            segments=[
                schemas.ClipSegment(clip_filename="piano.MP4", start=1.0, end=3.0, speed=1.0),
            ],
        )
        norm_short = director.validate_and_normalize_timeline(
            tl_short, clips, target_duration=15.0, tolerance=0.2
        )
        self.assertLessEqual(abs(norm_short.total_duration - 15.0), 0.2)
        for seg in norm_short.segments:
            clip = next(c for c in clips if c.filename == seg.clip_filename)
            self.assertGreaterEqual(seg.start, 0.0)
            self.assertLessEqual(seg.end, clip.duration)
            self.assertGreater(seg.end, seg.start)

        # 3. Unknown clip raises ValueError
        tl_bad = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=5.0,
            segments=[
                schemas.ClipSegment(clip_filename="unknown.MP4", start=0.0, end=5.0),
            ],
        )
        with self.assertRaises(ValueError):
            director.validate_and_normalize_timeline(tl_bad, clips, target_duration=5.0)

    def test_generate_timeline_mocked_genai_structured_output(self) -> None:
        transcript = _sample_transcript(duration=9.0)
        clips = _sample_clips()

        returned_tl = schemas.Timeline(
            voiceover_file="wrong_name.m4a",
            voiceover_duration=9.0,
            segments=[
                schemas.ClipSegment(
                    clip_filename="piano.MP4", start=0.0, end=5.0, ambient_volume=0.14
                ),
                schemas.ClipSegment(
                    clip_filename="study.MP4", start=0.0, end=4.0, ambient_volume=0.0
                ),
            ],
            editorial_notes="Matched Chopin to piano clip.",
        )

        captured: dict[str, Any] = {}

        class FakeConfig:
            def __init__(self, **kwargs: Any) -> None:
                captured["config_kwargs"] = kwargs

        fake_client = mock.MagicMock()

        def _fake_generate_content(**kwargs: Any) -> Any:
            captured["generate_kwargs"] = kwargs
            return py_types.SimpleNamespace(parsed=returned_tl, text=returned_tl.model_dump_json())

        fake_client.models.generate_content.side_effect = _fake_generate_content
        fake_genai = py_types.SimpleNamespace(Client=mock.MagicMock(return_value=fake_client))
        fake_types = py_types.SimpleNamespace(GenerateContentConfig=FakeConfig)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "timeline.json"
            with mock.patch.object(director, "genai", fake_genai), mock.patch.object(
                director, "types", fake_types
            ):
                result = director.generate_timeline(
                    transcript=transcript,
                    clips=clips,
                    output_path=out_path,
                    model="gemini-2.5-flash",
                    fix_instructions="Trim ending by 0.5s to remove black frame.",
                    previous_timeline=returned_tl,
                )

            self.assertTrue(out_path.is_file())
            self.assertEqual(result.voiceover_file, "voiceover.m4a")
            self.assertEqual(captured["config_kwargs"]["response_mime_type"], "application/json")
            self.assertIs(captured["config_kwargs"]["response_schema"], schemas.Timeline)
            self.assertIn(
                "Trim ending by 0.5s to remove black frame.",
                captured["generate_kwargs"]["contents"],
            )
            reloaded = schemas.Timeline.model_validate_json(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(reloaded.segments), 2)


class TestEditor(unittest.TestCase):
    """Tests for Stage 3 (editor.py)."""

    def test_parse_srt_standard_and_bom_and_malformed(self) -> None:
        srt_text = (
            "\ufeff1\r\n"
            "00:00:00,200 --> 00:00:01,500\r\n"
            "HELLO WORLD\r\n\r\n"
            "MALFORMED BLOCK WITHOUT TIMESTAMPS\r\n\r\n"
            "2\r\n"
            "00:00:02,000 --> 00:00:03,750\r\n"
            "SECOND LINE\r\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            srt_path = Path(tmp) / "subtitles.srt"
            srt_path.write_text(srt_text, encoding="utf-8")
            cues = editor.parse_srt(srt_path)
            self.assertEqual(cues, [(0.2, 1.5, "HELLO WORLD"), (2.0, 3.75, "SECOND LINE")])

            with self.assertRaises(FileNotFoundError):
                editor.parse_srt(Path(tmp) / "missing.srt")

    def test_normalize_audio_loudness_real_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_mp4 = _make_synthetic_video(
                tmp_dir / "quiet.mp4",
                width=360,
                height=640,
                fps=30,
                duration=2.0,
                audio_mode="tone",
                audio_volume="0.05",
            )
            norm_mp4 = tmp_dir / "normalized.mp4"

            out = editor.normalize_audio_loudness(raw_mp4, norm_mp4)
            self.assertEqual(out, norm_mp4)
            self.assertTrue(norm_mp4.is_file())
            self.assertGreater(norm_mp4.stat().st_size, 0)

            before_mean, _, _ = validator._check_audio_volume(raw_mp4)
            after_mean, _, _ = validator._check_audio_volume(norm_mp4)
            self.assertIsNotNone(before_mean)
            self.assertIsNotNone(after_mean)
            assert before_mean is not None and after_mean is not None
            # Quiet tone (~-29 dB) should be boosted closer to -14 LUFS
            self.assertGreater(after_mean, before_mean + 5.0)

            # Verify in-place replacement also works cleanly
            in_place = editor.normalize_audio_loudness(norm_mp4, norm_mp4)
            self.assertEqual(in_place, norm_mp4)
            self.assertTrue(norm_mp4.is_file())

    def test_fit_vertical_cover_scale_and_center_crop(self) -> None:
        class FakeClip:
            def __init__(self, w: int, h: int, rotation: int = 0, frame_shape: Optional[Tuple[int, int, int]] = None) -> None:
                self.size = (w, h)
                self.w = w
                self.h = h
                self.rotation = rotation
                self._frame_shape = frame_shape
                self.ops: List[Tuple[str, Any]] = []

            def get_frame(self, _t: float) -> Any:
                if self._frame_shape is None:
                    return py_types.SimpleNamespace(shape=(self.h, self.w, 3))
                return py_types.SimpleNamespace(shape=self._frame_shape)

            def resized(self, new_size: Tuple[int, int]) -> FakeClip:
                nxt = FakeClip(new_size[0], new_size[1])
                nxt.ops = [*self.ops, ("resized", new_size)]
                return nxt

            def cropped(self, x1: int, y1: int, x2: int, y2: int) -> FakeClip:
                nxt = FakeClip(x2 - x1, y2 - y1)
                nxt.ops = [*self.ops, ("cropped", (x1, y1, x2, y2))]
                return nxt

        # 16:9 landscape -> cover scale to 3413x1920, center crop to 1080x1920
        landscape = FakeClip(1920, 1080)
        fitted = editor.fit_vertical(landscape, 1080, 1920)
        self.assertEqual(fitted.size, (1080, 1920))
        self.assertEqual(fitted.ops[0], ("resized", (3413, 1920)))
        self.assertEqual(fitted.ops[1][0], "cropped")
        x1, y1, x2, y2 = fitted.ops[1][1]
        self.assertEqual((x2 - x1, y2 - y1), (1080, 1920))
        self.assertEqual(y1, 0)

        # Ultra-tall 1080x2400 -> center crop vertically without resizing
        tall = FakeClip(1080, 2400)
        fitted_tall = editor.fit_vertical(tall, 1080, 1920)
        self.assertEqual(fitted_tall.size, (1080, 1920))
        self.assertEqual(fitted_tall.ops, [("cropped", (0, 240, 1080, 2160))])

        # Already 1080x1920 -> no-op
        exact = FakeClip(1080, 1920)
        self.assertIs(editor.fit_vertical(exact, 1080, 1920), exact)

        # Rotated clip whose decoded frame shape is already portrait 1080x1920
        rotated = FakeClip(1920, 1080, rotation=90, frame_shape=(1920, 1080, 3))
        self.assertIs(editor.fit_vertical(rotated, 1080, 1920), rotated)

    def test_render_video_real_or_mocked(self) -> None:
        has_moviepy = (
            importlib.util.find_spec("moviepy") is not None
            and importlib.util.find_spec("PIL") is not None
            and importlib.util.find_spec("numpy") is not None
        )

        if has_moviepy:
            # Real MoviePy v2 + Pillow + FFmpeg end-to-end smoke test
            with tempfile.TemporaryDirectory() as tmp:
                day_dir = Path(tmp)
                _make_synthetic_video(
                    day_dir / "clip1.MP4", width=1280, height=720, fps=30, duration=3.0, audio_mode="tone"
                )
                vo_path = day_dir / "voiceover.m4a"
                _run_ffmpeg(
                    [
                        "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=2.0",
                        "-c:a", "aac", "-b:a", "128k", str(vo_path),
                    ]
                )
                srt_path = day_dir / "subtitles.srt"
                srt_path.write_text("1\n00:00:00,100 --> 00:00:01,800\nHELLO TIKTOK\n", encoding="utf-8")
                timeline = schemas.Timeline(
                    voiceover_file="voiceover.m4a",
                    voiceover_duration=2.0,
                    segments=[
                        schemas.ClipSegment(clip_filename="clip1.MP4", start=0.0, end=2.0, speed=1.0, ambient_volume=0.0)
                    ],
                )
                out_mp4 = day_dir / "output.mp4"
                editor.render_video(timeline, day_dir, srt_path, out_mp4, fps=30)
                prog = validator.run_programmatic_checks(out_mp4, expected_duration=2.0)
                self.assertTrue(prog.passed, f"Unexpected real render QA issues: {prog.issues}")
            return

        # Mocked MoviePy v2 render verification when moviepy/PIL are not installed
        closed_clips: List[str] = []
        recorded_calls: dict[str, Any] = {"effects": [], "volumes": [], "write_kwargs": None}

        class MockAudioClip:
            def __init__(self, name: str, duration: float = 4.0, fps: Optional[int] = 48000) -> None:
                self.name = name
                self.duration = duration
                self.fps = fps

            def with_volume_scaled(self, factor: float) -> MockAudioClip:
                recorded_calls["volumes"].append((self.name, factor))
                return MockAudioClip(f"{self.name}:vol={factor}", self.duration, self.fps)

            def subclipped(self, start: float, end: float) -> MockAudioClip:
                return MockAudioClip(f"{self.name}:sub", end - start, self.fps)

            def with_duration(self, duration: float) -> MockAudioClip:
                return MockAudioClip(self.name, duration, self.fps)

            def with_fps(self, fps: int) -> MockAudioClip:
                return MockAudioClip(self.name, self.duration, fps)

            def close(self) -> None:
                closed_clips.append(self.name)

        class MockVideoClip:
            def __init__(
                self,
                name: str,
                size: Tuple[int, int] = (1920, 1080),
                duration: float = 5.0,
                audio: Optional[MockAudioClip] = None,
            ) -> None:
                self.name = name
                self.size = size
                self.w, self.h = size
                self.duration = duration
                self.audio = audio
                self.rotation = 0
                self.fps = 30

            def subclipped(self, start: float, end: float) -> MockVideoClip:
                return MockVideoClip(f"{self.name}:sub", self.size, end - start, self.audio)

            def without_audio(self) -> MockVideoClip:
                return MockVideoClip(f"{self.name}:mute", self.size, self.duration, None)

            def with_effects(self, effects: List[Any]) -> MockVideoClip:
                recorded_calls["effects"].extend(effects)
                speed = effects[0].factor if effects else 1.0
                return MockVideoClip(
                    f"{self.name}:fx", self.size, self.duration / speed, self.audio
                )

            def with_volume_scaled(self, factor: float) -> MockVideoClip:
                recorded_calls["volumes"].append((self.name, factor))
                return MockVideoClip(f"{self.name}:vol", self.size, self.duration, self.audio)

            def resized(self, new_size: Tuple[int, int]) -> MockVideoClip:
                return MockVideoClip(f"{self.name}:resized", new_size, self.duration, self.audio)

            def cropped(self, x1: int, y1: int, x2: int, y2: int) -> MockVideoClip:
                return MockVideoClip(
                    f"{self.name}:cropped", (x2 - x1, y2 - y1), self.duration, self.audio
                )

            def with_position(self, _pos: Any) -> MockVideoClip:
                return self

            def with_start(self, _start: float) -> MockVideoClip:
                return self

            def with_duration(self, duration: float) -> MockVideoClip:
                return MockVideoClip(self.name, self.size, duration, self.audio)

            def with_audio(self, audio: Any) -> MockVideoClip:
                return MockVideoClip(self.name, self.size, self.duration, audio)

            def with_fps(self, fps: int) -> MockVideoClip:
                nxt = MockVideoClip(self.name, self.size, self.duration, self.audio)
                nxt.fps = fps
                return nxt

            def write_videofile(self, filename: str, **kwargs: Any) -> None:
                recorded_calls["write_kwargs"] = kwargs
                # Write a real tiny MP4 so normalize_audio_loudness runs for real!
                _make_synthetic_video(
                    Path(filename), width=360, height=640, fps=30, duration=1.5, audio_mode="tone"
                )

            def close(self) -> None:
                closed_clips.append(self.name)

        class FakeMultiplySpeed:
            def __init__(self, factor: float) -> None:
                self.factor = factor

        fake_vfx = py_types.SimpleNamespace(MultiplySpeed=FakeMultiplySpeed)

        def _fake_concat(clips_list: List[MockVideoClip], method: str = "compose") -> MockVideoClip:
            recorded_calls["concat_method"] = method
            total_dur = sum(c.duration for c in clips_list)
            aud = next((c.audio for c in clips_list if c.audio is not None), None)
            return MockVideoClip("concat", clips_list[0].size, total_dur, aud)

        def _fake_comp_video(clips_list: List[MockVideoClip], size: Tuple[int, int]) -> MockVideoClip:
            recorded_calls["composite_layers"] = len(clips_list)
            return MockVideoClip("composite", size, clips_list[0].duration, clips_list[0].audio)

        def _fake_comp_audio(tracks: List[MockAudioClip]) -> MockAudioClip:
            recorded_calls["audio_tracks"] = len(tracks)
            return MockAudioClip("mixed_audio", max(t.duration for t in tracks), fps=None)

        with tempfile.TemporaryDirectory() as tmp:
            day_dir = Path(tmp)
            (day_dir / "piano.MP4").write_bytes(b"raw")
            (day_dir / "study.MP4").write_bytes(b"raw")
            (day_dir / "voiceover.m4a").write_bytes(b"vo")
            srt_path = day_dir / "subtitles.srt"
            srt_path.write_text("1\n00:00:00,200 --> 00:00:02,000\nHELLO WORLD\n", encoding="utf-8")

            timeline = schemas.Timeline(
                voiceover_file="voiceover.m4a",
                voiceover_duration=4.0,
                segments=[
                    schemas.ClipSegment(
                        clip_filename="piano.MP4", start=0.0, end=2.0, speed=1.0, ambient_volume=0.14
                    ),
                    schemas.ClipSegment(
                        clip_filename="study.MP4", start=0.0, end=1.4, speed=0.7, ambient_volume=0.0
                    ),
                ],
            )
            out_path = day_dir / "output.mp4"

            with mock.patch.multiple(
                editor,
                VideoFileClip=lambda p: MockVideoClip(Path(p).name, (1920, 1080), 6.0, MockAudioClip(f"aud:{Path(p).name}", 6.0)),
                AudioFileClip=lambda p: MockAudioClip(Path(p).name, 4.0),
                CompositeVideoClip=_fake_comp_video,
                CompositeAudioClip=_fake_comp_audio,
                ImageClip=lambda _arr, transparent=True: MockVideoClip("caption", (1080, 120), 1.8),
                concatenate_videoclips=_fake_concat,
                vfx=fake_vfx,
                render_subtitle_overlay=lambda **kwargs: (object(), 1200),
            ):
                produced = editor.render_video(timeline, day_dir, srt_path, out_path, fps=30)

            self.assertEqual(produced, out_path)
            self.assertTrue(out_path.is_file())
            self.assertEqual(recorded_calls["concat_method"], "compose")
            self.assertEqual(recorded_calls["audio_tracks"], 2)  # ambient + voiceover
            self.assertEqual(recorded_calls["composite_layers"], 2)  # video + 1 caption
            self.assertTrue(any(isinstance(fx, FakeMultiplySpeed) and fx.factor == 0.7 for fx in recorded_calls["effects"]))
            self.assertTrue(any(vol == 0.14 for _, vol in recorded_calls["volumes"]))
            self.assertEqual(recorded_calls["write_kwargs"]["codec"], "libx264")
            self.assertEqual(recorded_calls["write_kwargs"]["audio_codec"], "aac")
            self.assertIn("yuv420p", recorded_calls["write_kwargs"]["ffmpeg_params"])
            self.assertGreater(len(closed_clips), 0)
            # Temp files cleaned up
            self.assertEqual(list(day_dir.glob(".tmp_render_*")), [])


class TestValidator(unittest.TestCase):
    """Tests for Stage 4 (validator.py)."""

    def test_programmatic_checks_valid_silent_black_wrong_specs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Valid 1080x1920 30fps h264+aac MP4 (3.0s) -> PASS
            valid_mp4 = _make_synthetic_video(
                tmp_dir / "valid.mp4",
                width=1080,
                height=1920,
                fps=30,
                duration=3.0,
                video_source="testsrc2",
                audio_mode="tone",
            )
            res_valid = validator.run_programmatic_checks(valid_mp4, expected_duration=3.0)
            self.assertTrue(res_valid.passed, f"Expected pass, got issues: {res_valid.issues}")
            self.assertEqual(res_valid.video_codec, "h264")
            self.assertEqual(res_valid.audio_codec, "aac")
            self.assertEqual((res_valid.width, res_valid.height), (1080, 1920))
            self.assertIsNotNone(res_valid.fps)
            self.assertAlmostEqual(res_valid.fps, 30.0, delta=0.5)
            self.assertIsNotNone(res_valid.duration_delta)
            self.assertLessEqual(res_valid.duration_delta, 0.3)
            self.assertFalse(res_valid.corrupted_frames_detected)
            self.assertEqual(res_valid.black_frame_intervals, [])

            # 2. Silent MP4 -> FAIL with critical audio issue
            silent_mp4 = _make_synthetic_video(
                tmp_dir / "silent.mp4",
                width=1080,
                height=1920,
                fps=30,
                duration=2.0,
                video_source="testsrc2",
                audio_mode="silent",
            )
            res_silent = validator.run_programmatic_checks(silent_mp4, expected_duration=2.0)
            self.assertFalse(res_silent.passed)
            self.assertTrue(
                any(i.category == "audio" and i.severity == "critical" for i in res_silent.issues)
            )

            # 3. Black-frame MP4 -> FAIL with critical black_frames issue
            black_mp4 = _make_synthetic_video(
                tmp_dir / "black.mp4",
                width=1080,
                height=1920,
                fps=30,
                duration=2.0,
                video_source="black",
                audio_mode="tone",
            )
            res_black = validator.run_programmatic_checks(black_mp4, expected_duration=2.0)
            self.assertFalse(res_black.passed)
            self.assertGreater(len(res_black.black_frame_intervals), 0)
            self.assertTrue(
                any(i.category == "black_frames" and i.severity == "critical" for i in res_black.issues)
            )

            # 4. Wrong resolution (1280x720) & wrong duration (4.0s vs 2.0s) & wrong fps (24) -> FAIL
            wrong_mp4 = _make_synthetic_video(
                tmp_dir / "wrong.mp4",
                width=1280,
                height=720,
                fps=24,
                duration=4.0,
                video_source="testsrc2",
                audio_mode="tone",
            )
            res_wrong = validator.run_programmatic_checks(wrong_mp4, expected_duration=2.0)
            self.assertFalse(res_wrong.passed)
            categories = {i.category for i in res_wrong.issues if i.severity == "critical"}
            self.assertIn("technical", categories)
            self.assertIn("duration", categories)

            # 5. Missing file -> FAIL
            res_missing = validator.run_programmatic_checks(tmp_dir / "missing.mp4", expected_duration=2.0)
            self.assertFalse(res_missing.passed)
            self.assertFalse(res_missing.file_exists)

            # 6. Keyframe extraction on valid MP4
            frames = validator.extract_keyframes(valid_mp4, tmp_dir / "frames", interval_seconds=1.0, max_frames=4)
            self.assertGreaterEqual(len(frames), 2)
            for _ts, frame_path in frames:
                self.assertTrue(frame_path.is_file())
                self.assertGreater(frame_path.stat().st_size, 0)

    def test_multimodal_audit_upload_cleanup_and_keyframe_fallback(self) -> None:
        transcript = _sample_transcript(duration=2.0)
        timeline = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=2.0,
            segments=[schemas.ClipSegment(clip_filename="piano.MP4", start=0.0, end=2.0)],
        )
        expected_mm = schemas.MultimodalQAResult(
            passed=True,
            score=95,
            issues=[],
            fix_instructions="",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = _make_synthetic_video(
                tmp_dir / "valid.mp4", width=1080, height=1920, fps=30, duration=2.0
            )

            # Case A: Upload -> PROCESSING -> ACTIVE -> audit -> delete cleanup
            processing_file = py_types.SimpleNamespace(
                name="files/abc123", state=py_types.SimpleNamespace(name="PROCESSING")
            )
            active_file = py_types.SimpleNamespace(
                name="files/abc123", state=py_types.SimpleNamespace(name="ACTIVE")
            )
            fake_client = mock.MagicMock()
            fake_client.files.upload.return_value = processing_file
            fake_client.files.get.return_value = active_file
            fake_client.models.generate_content.return_value = py_types.SimpleNamespace(
                parsed=expected_mm, text=expected_mm.model_dump_json()
            )
            fake_genai = py_types.SimpleNamespace(Client=mock.MagicMock(return_value=fake_client))
            fake_types = py_types.SimpleNamespace(
                GenerateContentConfig=lambda **kw: kw,
                Part=py_types.SimpleNamespace(from_bytes=lambda data, mime_type: ("bytes", mime_type, len(data))),
            )

            with mock.patch.object(validator, "genai", fake_genai), mock.patch.object(
                validator, "types", fake_types
            ), mock.patch.object(validator.time, "sleep", return_value=None):
                mm_res = validator.run_multimodal_audit(video_path, timeline, transcript)

            self.assertTrue(mm_res.passed)
            self.assertEqual(mm_res.score, 95)
            fake_client.files.get.assert_called_once_with(name="files/abc123")
            fake_client.files.delete.assert_called_once_with(name="files/abc123")

            # Case B: Upload fails -> keyframe fallback sends JPEG parts via types.Part.from_bytes
            fallback_client = mock.MagicMock()
            fallback_client.files.upload.side_effect = RuntimeError("Upload network error")
            fallback_client.models.generate_content.return_value = py_types.SimpleNamespace(
                parsed=expected_mm, text=expected_mm.model_dump_json()
            )
            fallback_genai = py_types.SimpleNamespace(
                Client=mock.MagicMock(return_value=fallback_client)
            )
            with mock.patch.object(validator, "genai", fallback_genai), mock.patch.object(
                validator, "types", fake_types
            ):
                fb_res = validator.run_multimodal_audit(
                    video_path, timeline, transcript, use_keyframes_fallback=True
                )

            self.assertTrue(fb_res.passed)
            sent_contents = fallback_client.models.generate_content.call_args.kwargs["contents"]
            self.assertTrue(
                any(isinstance(item, tuple) and item[1] == "image/jpeg" and item[2] > 0 for item in sent_contents)
            )

            # Case C: validate_video persists qa_report.json and combines Layer A + Layer B
            report_path = tmp_dir / "qa_report.json"
            failed_mm = schemas.MultimodalQAResult(
                passed=False,
                score=60,
                issues=[
                    schemas.QAIssue(
                        category="semantic_alignment",
                        severity="critical",
                        timestamp="00:00-00:02",
                        description="Clip does not match spoken topic",
                        suggested_fix="Use piano.MP4 during 00:00-00:02.",
                    )
                ],
                fix_instructions="Replace opening clip with piano.MP4.",
            )
            with mock.patch.object(validator, "run_multimodal_audit", return_value=failed_mm):
                qa_report = validator.validate_video(
                    video_path=video_path,
                    timeline=timeline,
                    transcript=transcript,
                    report_path=report_path,
                    attempt=1,
                    run_multimodal=True,
                )

            self.assertFalse(qa_report.passed)
            self.assertEqual(qa_report.score, 60)
            self.assertIn("Replace opening clip with piano.MP4.", qa_report.fix_instructions)
            self.assertTrue(report_path.is_file())
            persisted = schemas.QAReport.model_validate_json(report_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted.passed, False)
            self.assertEqual(persisted.attempt, 1)


class TestSoundEditor(unittest.TestCase):
    """Tests for the Sound Editor role (sound_editor.py) with real FFmpeg DSP."""

    def test_analyze_plan_and_master_voiceover_real_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            day_dir = Path(tmp)
            raw_vo = day_dir / "Day-1.m4a"
            # Generate a quiet (-30 dB) synthetic voice-range tone with subtle background hiss
            _run_ffmpeg(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=220:sample_rate=48000:duration=3.0",
                    "-af",
                    "volume=-26dB",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    str(raw_vo),
                ]
            )

            before = sound_editor.analyze_audio(raw_vo)
            self.assertAlmostEqual(before.duration, 3.0, delta=0.15)
            self.assertIsNotNone(before.mean_db)
            self.assertLess(before.mean_db or 0.0, -24.0)

            plan = sound_editor.build_sound_plan(before, preset="podcast")
            self.assertEqual(plan.preset, "podcast")
            self.assertIn("highpass=", sound_editor.build_vocal_filter_chain(plan))
            self.assertIn("afftdn=", sound_editor.build_vocal_filter_chain(plan))
            self.assertIn("deesser=", sound_editor.build_vocal_filter_chain(plan))
            self.assertIn("acompressor=", sound_editor.build_vocal_filter_chain(plan))
            self.assertIn("alimiter=", sound_editor.build_vocal_filter_chain(plan))

            mastered_path, report = sound_editor.master_voiceover(
                audio_path=raw_vo,
                output_dir=day_dir,
                preset="podcast",
            )

            self.assertEqual(mastered_path, day_dir / sound_editor.MASTERED_VOICEOVER_FILENAME)
            self.assertTrue(mastered_path.is_file())
            report_path = day_dir / sound_editor.SOUND_REPORT_FILENAME
            self.assertTrue(report_path.is_file())

            # Verify JSON roundtrip, preserved duration, and boosted broadcast loudness
            restored = schemas.SoundEditReport.model_validate_json(
                report_path.read_text(encoding="utf-8")
            )
            self.assertEqual(restored.output_audio, sound_editor.MASTERED_VOICEOVER_FILENAME)
            self.assertAlmostEqual(report.after.duration, before.duration, delta=0.15)
            self.assertIsNotNone(report.after.mean_db)
            self.assertGreater((report.after.mean_db or -99.0), (before.mean_db or 0.0) + 5.0)
            # Re-running discover_voiceover must ignore voiceover_mastered.m4a
            self.assertEqual(pipeline_main.discover_voiceover(day_dir), raw_vo)


class TestMainPipeline(unittest.TestCase):
    """End-to-end mocked tests for main.py CLI and QA retry loop."""

    def test_discover_voiceover_case_insensitive_and_preferred(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            day_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                pipeline_main.discover_voiceover(day_dir)

            (day_dir / "bg_music.mp3").write_bytes(b"a")
            (day_dir / "Voiceover_Day1.M4A").write_bytes(b"b")
            chosen = pipeline_main.discover_voiceover(day_dir)
            self.assertEqual(chosen.name, "Voiceover_Day1.M4A")

    def test_run_pipeline_qa_retry_loop_passes_on_retry(self) -> None:
        transcript = _sample_transcript(duration=5.0)
        clips = _sample_clips()
        tl_attempt_1 = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=5.0,
            segments=[schemas.ClipSegment(clip_filename="study.MP4", start=0.0, end=5.0)],
        )
        tl_attempt_2 = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=5.0,
            segments=[schemas.ClipSegment(clip_filename="piano.MP4", start=0.0, end=5.0, ambient_volume=0.14)],
        )

        prog_ok = schemas.ProgrammaticQAResult(passed=True, file_exists=True)
        qa_fail_1 = schemas.QAReport(
            passed=False,
            score=55,
            attempt=1,
            programmatic=prog_ok,
            issues=[
                schemas.QAIssue(
                    category="semantic_alignment",
                    severity="critical",
                    description="Wrong clip for Chopin mention.",
                    suggested_fix="Use piano.MP4.",
                )
            ],
            fix_instructions="Switch 0:00-0:05 to piano.MP4 with 0.14 ambient volume.",
        )
        qa_pass_2 = schemas.QAReport(
            passed=True,
            score=96,
            attempt=2,
            programmatic=prog_ok,
            issues=[],
            fix_instructions="",
        )

        with tempfile.TemporaryDirectory() as tmp:
            day_dir = Path(tmp)
            (day_dir / "voiceover.m4a").write_bytes(b"vo")
            srt_path = day_dir / "subtitles.srt"
            tr_path = day_dir / "transcript.json"

            director_calls: List[dict[str, Any]] = []

            def _fake_generate_timeline(**kwargs: Any) -> schemas.Timeline:
                director_calls.append(kwargs)
                return tl_attempt_1 if len(director_calls) == 1 else tl_attempt_2

            fake_sound_report = schemas.SoundEditReport(
                input_audio="voiceover.m4a",
                output_audio=sound_editor.MASTERED_VOICEOVER_FILENAME,
                preset="podcast",
                plan=schemas.SoundDesignPlan(preset="podcast"),
                before=schemas.AudioProfile(duration=5.0),
                after=schemas.AudioProfile(duration=5.0, integrated_lufs=-14.0),
                filter_chain="highpass=f=85",
            )
            mastered_vo = day_dir / sound_editor.MASTERED_VOICEOVER_FILENAME

            with mock.patch.object(
                transcriber, "transcribe_voiceover", return_value=(transcript, tr_path, srt_path)
            ) as mock_tr, mock.patch.object(
                sound_editor, "master_voiceover", return_value=(mastered_vo, fake_sound_report)
            ) as mock_sound, mock.patch.object(
                director, "discover_clips", return_value=clips
            ), mock.patch.object(
                director, "generate_timeline", side_effect=_fake_generate_timeline
            ), mock.patch.object(
                editor, "render_video", return_value=day_dir / "output.mp4"
            ) as mock_render, mock.patch.object(
                validator, "validate_video", side_effect=[qa_fail_1, qa_pass_2]
            ) as mock_val:
                final_report = pipeline_main.run_pipeline(
                    day_dir=day_dir,
                    max_retries=2,
                )

            self.assertTrue(final_report.passed)
            self.assertEqual(final_report.attempt, 2)
            self.assertEqual(mock_tr.call_count, 1)
            self.assertEqual(mock_sound.call_count, 1)
            self.assertEqual(
                director_calls[0]["transcript"].audio_file,
                sound_editor.MASTERED_VOICEOVER_FILENAME,
            )
            self.assertEqual(len(director_calls), 2)
            self.assertEqual(mock_render.call_count, 2)
            self.assertEqual(mock_val.call_count, 2)

            # Attempt 1 had no fix_instructions; Attempt 2 received QA fix_instructions & previous_timeline
            self.assertIsNone(director_calls[0]["fix_instructions"])
            self.assertIsNone(director_calls[0]["previous_timeline"])
            self.assertEqual(
                director_calls[1]["fix_instructions"],
                "Switch 0:00-0:05 to piano.MP4 with 0.14 ambient volume.",
            )
            self.assertEqual(director_calls[1]["previous_timeline"], tl_attempt_1)
            self.assertTrue((day_dir / "qa_report.json").is_file())

    def test_run_pipeline_exhausts_max_retries_and_skip_transcription(self) -> None:
        transcript = _sample_transcript(duration=5.0)
        clips = _sample_clips()
        tl = schemas.Timeline(
            voiceover_file="voiceover.m4a",
            voiceover_duration=5.0,
            segments=[schemas.ClipSegment(clip_filename="piano.MP4", start=0.0, end=5.0)],
        )
        prog_fail = schemas.ProgrammaticQAResult(passed=False, file_exists=True)

        def _make_fail_report(attempt: int) -> schemas.QAReport:
            return schemas.QAReport(
                passed=False,
                score=40,
                attempt=attempt,
                programmatic=prog_fail,
                issues=[
                    schemas.QAIssue(
                        category="black_frames",
                        severity="critical",
                        timestamp="0.00s-0.50s",
                        description="Black frame detected",
                        suggested_fix="Trim opening 0.5s",
                    )
                ],
                fix_instructions="",  # verify fallback issue formatting
            )

        with tempfile.TemporaryDirectory() as tmp:
            day_dir = Path(tmp)
            (day_dir / "voiceover.m4a").write_bytes(b"vo")
            (day_dir / "transcript.json").write_text(transcript.model_dump_json(), encoding="utf-8")
            (day_dir / "subtitles.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHI\n", encoding="utf-8")

            director_calls: List[dict[str, Any]] = []

            def _fake_generate(**kwargs: Any) -> schemas.Timeline:
                director_calls.append(kwargs)
                return tl

            with mock.patch.object(transcriber, "transcribe_voiceover") as mock_tr, mock.patch.object(
                director, "discover_clips", return_value=clips
            ), mock.patch.object(
                director, "generate_timeline", side_effect=_fake_generate
            ), mock.patch.object(
                editor, "render_video", return_value=day_dir / "output.mp4"
            ), mock.patch.object(
                validator,
                "validate_video",
                side_effect=[_make_fail_report(1), _make_fail_report(2), _make_fail_report(3)],
            ):
                exit_code = pipeline_main.main(
                    [
                        str(day_dir),
                        "--max-retries",
                        "2",
                        "--skip-transcription",
                        "--skip-sound-editor",
                        "--skip-multimodal-qa",
                    ]
                )

            self.assertEqual(exit_code, 1)
            mock_tr.assert_not_called()  # reused existing transcript.json & subtitles.srt
            self.assertEqual(len(director_calls), 3)  # initial + 2 retries
            self.assertIn("Black frame detected", director_calls[1]["fix_instructions"])
            self.assertIn("Trim opening 0.5s", director_calls[1]["fix_instructions"])
            self.assertTrue((day_dir / "qa_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
