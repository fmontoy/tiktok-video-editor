## VOICEOVER OVERVIEW
- voiceover_file: {{voiceover_filename}}
- language: {{language}}
- voiceover_duration: {{voiceover_duration}}s
- required_total_output_duration: {{voiceover_duration}}s (acceptable range: [{{min_total}}s, {{max_total}}s], within ±0.2s)
- target_pacing_guide: Aim for ~{{min_recommended_cuts}}-{{max_recommended_cuts}} dynamic cuts (avg ~2.0s-4.0s per shot, 2-3 rapid hook cuts in 0:00-0:04, rapid 1.5s-2.0s outro montage).

## FULL TRANSCRIPT
{{full_text}}

## TIMESTAMPED TRANSCRIPT SEGMENTS
{{transcript_segments}}

## DETECTED SILENCE GAPS (>0.6s)
{{silence_gaps}}

## AVAILABLE VIDEO CLIPS (STRICT BOUNDS)
{{available_clips}}{{qa_feedback_section}}

## TASK
Design a dynamic, high-retention editing Timeline for '{{voiceover_filename}}'. Use fresh, non-overlapping timestamp ranges across the full duration of each available clip, avoid repeating the same clip window consecutively, and cut on spoken thought transitions. Double-check that every segment satisfies 0.0 <= start < end <= clip.duration and that sum((end - start) / speed) equals {{voiceover_duration}}s (±0.2s).
