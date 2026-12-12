"""Beat / drop detection + optional lyric timestamps. Owner: Dev 1.

TODO(Dev 1):
  - librosa.load + librosa.beat.beat_track -> bpm, beats (seconds)
  - librosa.feature.rms with a 12-15 s sliding window -> best_window
  - extract_lyrics=True: faster-whisper (tiny/base, word_timestamps=True) on best_window only
  - caller saves the result to {job_dir}/audio_analysis.json
"""

import fixtures
from schemas import AudioAnalysis


def analyze_audio(wav_path: str, extract_lyrics: bool = False) -> AudioAnalysis:
    _ = (wav_path, extract_lyrics)
    # STUB: returns mock data from backend/fixtures/audio_analysis.json.
    return fixtures.load_audio_analysis()
