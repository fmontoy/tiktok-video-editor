"""Sound Editor role: studio vocal enhancement, noise reduction, and mastering.

Transforms raw microphone/phone voiceovers into crisp, warm, broadcast-ready
TikTok / Reels narration using FFmpeg's professional DSP pipeline:
1. Acoustic diagnostics (`ffprobe`, `volumedetect`, EBU R128 loudness scan).
2. Adaptive mastering plan from curated presets (`podcast`, `broadcast`,
   `cinematic`, `natural`) tuned to the recording's measured loudness/dynamics.
3. Full vocal chain: high-pass rumble cut, ultrasonic low-pass, FFT broadband
   denoising (`afftdn`), 4-band vocal EQ (warmth, mud cut, phone-speaker
   presence, subtle studio air), de-essing (`deesser`), smooth vocal
   compression (`acompressor`), brickwall limiting (`alimiter`), and true
   two-pass EBU R128 loudness mastering (`loudnorm` to `-14 LUFS`, `-1.5 dBTP`).
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from schemas import AudioProfile, SoundDesignPlan, SoundEditReport

logger = logging.getLogger(__name__)

SoundPreset = Literal["podcast", "broadcast", "cinematic", "natural"]

MASTERED_VOICEOVER_FILENAME: str = "voiceover_mastered.m4a"
SOUND_REPORT_FILENAME: str = "sound_report.json"

_MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?|-inf)\s*dB", re.IGNORECASE)
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?|-inf)\s*dB", re.IGNORECASE)
_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


_PRESET_DEFAULTS: Dict[str, Dict[str, float]] = {
    "podcast": {
        "highpass_hz": 85,
        "lowpass_hz": 15500,
        "denoise_strength_db": 10.0,
        "noise_floor_db": -28.0,
        "warmth_gain_db": 1.8,
        "mud_cut_db": -2.2,
        "presence_gain_db": 2.6,
        "air_gain_db": 1.2,
        "deesser_intensity": 0.35,
        "compression_threshold_db": -18.0,
        "compression_ratio": 3.0,
        "target_lufs": -14.0,
        "true_peak_db": -1.5,
    },
    "broadcast": {
        "highpass_hz": 95,
        "lowpass_hz": 16000,
        "denoise_strength_db": 12.0,
        "noise_floor_db": -26.0,
        "warmth_gain_db": 1.2,
        "mud_cut_db": -2.8,
        "presence_gain_db": 3.4,
        "air_gain_db": 1.6,
        "deesser_intensity": 0.42,
        "compression_threshold_db": -20.0,
        "compression_ratio": 3.8,
        "target_lufs": -13.5,
        "true_peak_db": -1.5,
    },
    "cinematic": {
        "highpass_hz": 75,
        "lowpass_hz": 16500,
        "denoise_strength_db": 8.0,
        "noise_floor_db": -30.0,
        "warmth_gain_db": 2.4,
        "mud_cut_db": -1.8,
        "presence_gain_db": 1.8,
        "air_gain_db": 1.0,
        "deesser_intensity": 0.28,
        "compression_threshold_db": -16.0,
        "compression_ratio": 2.4,
        "target_lufs": -14.5,
        "true_peak_db": -1.5,
    },
    "natural": {
        "highpass_hz": 80,
        "lowpass_hz": 16500,
        "denoise_strength_db": 6.0,
        "noise_floor_db": -32.0,
        "warmth_gain_db": 0.8,
        "mud_cut_db": -1.2,
        "presence_gain_db": 1.2,
        "air_gain_db": 0.5,
        "deesser_intensity": 0.20,
        "compression_threshold_db": -15.0,
        "compression_ratio": 2.0,
        "target_lufs": -14.0,
        "true_peak_db": -1.5,
    },
}


def _parse_float(raw: Optional[object]) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("", "-inf", "inf", "nan", "n/a"):
        return None
    try:
        val = float(s)
        return round(val, 2) if math.isfinite(val) else None
    except ValueError:
        return None


def _run_loudnorm_scan(
    audio_path: Path,
    pre_filters: Optional[str] = None,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.5,
    lra: float = 11.0,
) -> Dict[str, str]:
    """Run an FFmpeg EBU R128 loudnorm analysis pass and return its JSON stats."""
    loudnorm_filter = (
        f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA={lra}:print_format=json"
    )
    af_chain = f"{pre_filters},{loudnorm_filter}" if pre_filters else loudnorm_filter

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(audio_path),
        "-af",
        af_chain,
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        logger.warning(
            "FFmpeg loudnorm scan returned exit %d for '%s': %s",
            proc.returncode,
            audio_path.name,
            proc.stderr.strip()[-300:],
        )
        return {}

    matches = _LOUDNORM_JSON_RE.findall(proc.stderr or "")
    if not matches:
        return {}
    try:
        parsed = json.loads(matches[-1])
        return {str(k): str(v) for k, v in parsed.items()}
    except json.JSONDecodeError:
        return {}


def analyze_audio(audio_path: Path) -> AudioProfile:
    """Inspect a voiceover audio file using ffprobe, volumedetect, and EBU R128.

    Args:
        audio_path: Path to the audio file to inspect.

    Returns:
        Measured :class:`AudioProfile`.
    """
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found for analysis: {audio_path}")

    duration = 0.0
    sample_rate: Optional[int] = None
    channels: Optional[int] = None

    probe_cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(audio_path),
    ]
    probe_proc = subprocess.run(probe_cmd, capture_output=True, text=True, check=False)
    if probe_proc.returncode == 0 and probe_proc.stdout.strip():
        try:
            payload = json.loads(probe_proc.stdout)
            duration = float(payload.get("format", {}).get("duration", 0.0) or 0.0)
            for stream in payload.get("streams", []):
                if stream.get("codec_type") == "audio":
                    if stream.get("sample_rate"):
                        sample_rate = int(stream["sample_rate"])
                    if stream.get("channels"):
                        channels = int(stream["channels"])
                    if duration <= 0.0 and stream.get("duration"):
                        duration = float(stream["duration"])
                    break
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse ffprobe audio metadata: %s", exc)

    # Measure mean / peak dB via volumedetect
    vol_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(audio_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    vol_proc = subprocess.run(vol_cmd, capture_output=True, text=True, check=False)
    stderr_text = vol_proc.stderr or ""
    mean_match = _MEAN_VOL_RE.search(stderr_text)
    max_match = _MAX_VOL_RE.search(stderr_text)
    mean_db = _parse_float(mean_match.group(1)) if mean_match else None
    max_db = _parse_float(max_match.group(1)) if max_match else None

    # Measure integrated LUFS / True Peak / LRA
    ln_stats = _run_loudnorm_scan(audio_path)
    integrated_lufs = _parse_float(ln_stats.get("input_i"))
    true_peak_db = _parse_float(ln_stats.get("input_tp"))
    loudness_range_lu = _parse_float(ln_stats.get("input_lra"))

    return AudioProfile(
        duration=round(max(0.0, duration), 3),
        sample_rate=sample_rate,
        channels=channels,
        mean_db=mean_db,
        max_db=max_db,
        integrated_lufs=integrated_lufs,
        true_peak_db=true_peak_db,
        loudness_range_lu=loudness_range_lu,
    )


def build_sound_plan(
    profile: AudioProfile,
    preset: SoundPreset = "podcast",
) -> SoundDesignPlan:
    """Create an adaptive :class:`SoundDesignPlan` tailored to measured acoustics.

    Starts from the requested studio preset and adapts compression, denoising,
    and threshold parameters based on the input recording's measured loudness
    and dynamic range.
    """
    if preset not in _PRESET_DEFAULTS:
        raise ValueError(
            f"Unsupported sound preset '{preset}'. Choose from: {', '.join(_PRESET_DEFAULTS)}"
        )

    cfg = dict(_PRESET_DEFAULTS[preset])
    notes: List[str] = [f"Base preset: {preset}."]

    # Adapt to dynamic range (wide LRA benefits from firmer leveling on mobile speakers)
    if profile.loudness_range_lu is not None and profile.loudness_range_lu > 10.0:
        cfg["compression_ratio"] = min(5.0, round(cfg["compression_ratio"] + 0.6, 2))
        notes.append(
            f"High dynamic range detected (LRA={profile.loudness_range_lu:.1f} LU); "
            f"increased compression ratio to {cfg['compression_ratio']}:1."
        )

    # Adapt to quiet raw recordings so compressor threshold actually engages cleanly
    if profile.mean_db is not None and profile.mean_db < -26.0:
        cfg["compression_threshold_db"] = max(-28.0, round(profile.mean_db + 4.0, 1))
        cfg["denoise_strength_db"] = min(14.0, round(cfg["denoise_strength_db"] + 2.0, 1))
        notes.append(
            f"Quiet raw voiceover ({profile.mean_db:.1f} dB mean); lowered compressor threshold "
            f"to {cfg['compression_threshold_db']:.1f} dB and boosted denoising."
        )
    elif profile.max_db is not None and profile.max_db > -1.0:
        # Hot/near-clipping input: keep denoising gentle so we don't introduce artifacts
        cfg["denoise_strength_db"] = max(4.0, round(cfg["denoise_strength_db"] - 2.0, 1))
        notes.append(
            f"Hot input peaks ({profile.max_db:.1f} dB); using gentle denoising and lookahead limiting."
        )

    return SoundDesignPlan(
        preset=preset,
        highpass_hz=int(cfg["highpass_hz"]),
        lowpass_hz=int(cfg["lowpass_hz"]),
        denoise_strength_db=float(cfg["denoise_strength_db"]),
        noise_floor_db=float(cfg["noise_floor_db"]),
        warmth_gain_db=float(cfg["warmth_gain_db"]),
        mud_cut_db=float(cfg["mud_cut_db"]),
        presence_gain_db=float(cfg["presence_gain_db"]),
        air_gain_db=float(cfg["air_gain_db"]),
        deesser_intensity=float(cfg["deesser_intensity"]),
        compression_threshold_db=float(cfg["compression_threshold_db"]),
        compression_ratio=float(cfg["compression_ratio"]),
        target_lufs=float(cfg["target_lufs"]),
        true_peak_db=float(cfg["true_peak_db"]),
        notes=" ".join(notes),
    )


def build_vocal_filter_chain(plan: SoundDesignPlan) -> str:
    """Build the deterministic FFmpeg DSP filter chain (pre-loudnorm) for vocal polish."""
    filters: List[str] = [
        # 1. Remove sub-bass rumble, AC hum, and mic handling plosives
        f"highpass=f={plan.highpass_hz}",
        # 2. Trim harsh ultrasonic hiss above vocal range
        f"lowpass=f={plan.lowpass_hz}",
    ]

    # 3. FFT broadband noise reduction (room tone / fan / mic hiss)
    if plan.denoise_strength_db > 0.0:
        filters.append(
            f"afftdn=nf={plan.noise_floor_db:.1f}:nr={plan.denoise_strength_db:.1f}:nt=w"
        )

    # 4. 4-band broadcast vocal EQ
    if abs(plan.warmth_gain_db) >= 0.1:
        filters.append(f"equalizer=f=180:t=q:w=1.2:g={plan.warmth_gain_db:.2f}")
    if abs(plan.mud_cut_db) >= 0.1:
        filters.append(f"equalizer=f=380:t=q:w=1.5:g={plan.mud_cut_db:.2f}")
    if abs(plan.presence_gain_db) >= 0.1:
        filters.append(f"equalizer=f=3200:t=q:w=1.3:g={plan.presence_gain_db:.2f}")
    if abs(plan.air_gain_db) >= 0.1:
        filters.append(f"equalizer=f=10000:t=q:w=1.0:g={plan.air_gain_db:.2f}")

    # 5. De-esser to smooth harsh sibilants ('S' / 'SH')
    if plan.deesser_intensity > 0.0:
        filters.append(f"deesser=i={plan.deesser_intensity:.2f}:m=0.5:f=0.5:s=o")

    # 6. Smooth vocal dynamics compression
    filters.append(
        f"acompressor=threshold={plan.compression_threshold_db:.1f}dB"
        f":ratio={plan.compression_ratio:.2f}:attack=10:release=120:makeup=2"
    )

    # 7. Transparent lookahead peak limiter (~ -1.5 dBFS)
    limit_linear = round(10 ** (plan.true_peak_db / 20.0), 4)
    limit_linear = max(0.0625, min(1.0, limit_linear))
    filters.append(f"alimiter=limit={limit_linear}:level=disabled")

    return ",".join(filters)


def master_voiceover(
    audio_path: Path,
    output_dir: Path,
    preset: SoundPreset = "podcast",
    output_filename: str = MASTERED_VOICEOVER_FILENAME,
    report_filename: str = SOUND_REPORT_FILENAME,
) -> Tuple[Path, SoundEditReport]:
    """Master a voiceover file to studio quality using FFmpeg DSP + 2-pass EBU R128.

    Analyzes the input recording, builds an adaptive mastering plan for the
    requested preset, applies noise reduction + EQ + de-essing + compression +
    peak limiting + two-pass EBU R128 loudness normalization, saves the mastered
    track and ``sound_report.json`` in ``output_dir``, and returns both.

    Args:
        audio_path: Path to the input voiceover (raw or silence-trimmed).
        output_dir: Directory where ``voiceover_mastered.m4a`` and
            ``sound_report.json`` will be written.
        preset: Mastering style (``podcast``, ``broadcast``, ``cinematic``, ``natural``).
        output_filename: Output mastered audio filename.
        report_filename: Output JSON sound report filename.

    Returns:
        Tuple of ``(mastered_audio_path, SoundEditReport)``.
    """
    audio_path = Path(audio_path)
    output_dir = Path(output_dir)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Voiceover file not found for Sound Editor: {audio_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    mastered_path = output_dir / output_filename
    report_path = output_dir / report_filename

    logger.info(
        "Sound Editor: Analyzing '%s' (preset=%s)...",
        audio_path.name,
        preset,
    )
    before_profile = analyze_audio(audio_path)
    plan = build_sound_plan(before_profile, preset=preset)
    vocal_chain = build_vocal_filter_chain(plan)

    # Pass 1: Measure post-FX loudness for transparent two-pass linear EBU R128
    ln_stats = _run_loudnorm_scan(
        audio_path=audio_path,
        pre_filters=vocal_chain,
        target_lufs=plan.target_lufs,
        true_peak_db=plan.true_peak_db,
        lra=11.0,
    )

    measured_i = _parse_float(ln_stats.get("input_i"))
    measured_tp = _parse_float(ln_stats.get("input_tp"))
    measured_lra = _parse_float(ln_stats.get("input_lra"))
    measured_thresh = _parse_float(ln_stats.get("input_thresh"))
    target_offset = _parse_float(ln_stats.get("target_offset"))

    if None not in (measured_i, measured_tp, measured_lra, measured_thresh, target_offset):
        loudnorm_pass2 = (
            f"loudnorm=I={plan.target_lufs}:TP={plan.true_peak_db}:LRA=11.0"
            f":measured_I={measured_i}:measured_TP={measured_tp}"
            f":measured_LRA={measured_lra}:measured_thresh={measured_thresh}"
            f":offset={target_offset}:linear=true"
        )
    else:
        # Fallback to single-pass loudnorm if analysis metrics were unavailable (e.g. very short clip)
        loudnorm_pass2 = (
            f"loudnorm=I={plan.target_lufs}:TP={plan.true_peak_db}:LRA=11.0"
        )

    full_chain = f"{vocal_chain},{loudnorm_pass2}"

    # Render atomically via temp file in case input and output ever share a path
    temp_target = output_dir / f".tmp_{output_filename}"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-af",
        full_chain,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(temp_target),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not temp_target.is_file():
        if temp_target.exists():
            temp_target.unlink(missing_ok=True)
        raise RuntimeError(
            f"Sound Editor mastering failed for '{audio_path}' "
            f"(exit {proc.returncode}): {proc.stderr.strip()}"
        )

    temp_target.replace(mastered_path)
    after_profile = analyze_audio(mastered_path)

    report = SoundEditReport(
        input_audio=audio_path.name,
        output_audio=mastered_path.name,
        preset=preset,
        plan=plan,
        before=before_profile,
        after=after_profile,
        filter_chain=full_chain,
    )
    report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Sound Editor complete: '%s' -> '%s' (LUFS: %s -> %s, peak: %s -> %s dB, duration=%.2fs)",
        audio_path.name,
        mastered_path.name,
        f"{before_profile.integrated_lufs:.1f}" if before_profile.integrated_lufs is not None else "n/a",
        f"{after_profile.integrated_lufs:.1f}" if after_profile.integrated_lufs is not None else "n/a",
        f"{before_profile.max_db:.1f}" if before_profile.max_db is not None else "n/a",
        f"{after_profile.max_db:.1f}" if after_profile.max_db is not None else "n/a",
        after_profile.duration,
    )
    return mastered_path, report


__all__ = [
    "MASTERED_VOICEOVER_FILENAME",
    "SOUND_REPORT_FILENAME",
    "SoundPreset",
    "analyze_audio",
    "build_sound_plan",
    "build_vocal_filter_chain",
    "master_voiceover",
]
