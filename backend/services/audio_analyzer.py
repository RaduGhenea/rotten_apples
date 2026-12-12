"""Beat / energy analysis and optional lyric timestamps. Owner: Dev 1."""

import logging
import threading
from pathlib import Path

from schemas import AudioAnalysis

log = logging.getLogger(__name__)

_WHISPER_MODEL = None
_WHISPER_MODEL_LOCK = threading.Lock()

_SAMPLE_RATE = 22_050
_HOP_LENGTH = 512
_RMS_FRAME_LENGTH = 2_048
_ENERGY_WINDOW_SECONDS = 12.5
_ENERGY_WINDOW_STEP_SECONDS = 1.0
_WHISPER_SAMPLE_RATE = 16_000


def _load_whisper_model():
    """Load and reuse the small CPU model only when lyric extraction is requested."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        with _WHISPER_MODEL_LOCK:
            if _WHISPER_MODEL is None:
                from faster_whisper import WhisperModel

                _WHISPER_MODEL = WhisperModel(
                    "tiny",
                    device="cpu",
                    compute_type="int8",
                )
    return _WHISPER_MODEL


def _best_energy_window(audio, sample_rate: int, librosa, numpy) -> dict[str, float]:
    """Select the 12.5-second window with the highest mean frame-level RMS."""
    duration = len(audio) / sample_rate
    window_length = min(_ENERGY_WINDOW_SECONDS, duration)
    last_start = max(0.0, duration - window_length)

    starts = [
        float(start)
        for start in numpy.arange(0.0, last_start, _ENERGY_WINDOW_STEP_SECONDS)
    ]
    starts.append(last_start)

    rms = librosa.feature.rms(
        y=audio,
        frame_length=_RMS_FRAME_LENGTH,
        hop_length=_HOP_LENGTH,
    )[0]
    rms_times = librosa.frames_to_time(
        numpy.arange(len(rms)),
        sr=sample_rate,
        hop_length=_HOP_LENGTH,
    )

    best_start = 0.0
    best_energy = -1.0
    for start in starts:
        end = min(start + window_length, duration)
        first_frame = int(numpy.searchsorted(rms_times, start, side="left"))
        after_last_frame = int(numpy.searchsorted(rms_times, end, side="left"))
        window_rms = rms[first_frame:after_last_frame]
        energy = float(numpy.mean(window_rms)) if len(window_rms) else 0.0
        if energy > best_energy:
            best_start = start
            best_energy = energy

    # librosa returns normalized floating-point samples, so RMS is naturally
    # in [0, 1] for ordinary audio. Clamp to satisfy the shared schema.
    return {
        "start": float(best_start),
        "end": float(min(best_start + window_length, duration)),
        "energy_score": float(numpy.clip(best_energy, 0.0, 1.0)),
    }


def _extract_words(
    audio,
    sample_rate: int,
    window_start: float,
    window_end: float,
    librosa,
    numpy,
) -> list[dict[str, float | str]]:
    """Transcribe only the selected audio slice and return absolute timestamps."""
    start_sample = max(0, int(round(window_start * sample_rate)))
    end_sample = min(len(audio), int(round(window_end * sample_rate)))
    window_audio = audio[start_sample:end_sample]
    if not len(window_audio):
        return []

    whisper_audio = librosa.resample(
        window_audio,
        orig_sr=sample_rate,
        target_sr=_WHISPER_SAMPLE_RATE,
    )
    whisper_audio = numpy.asarray(whisper_audio, dtype=numpy.float32)
    model = _load_whisper_model()
    segments, _info = model.transcribe(
        whisper_audio,
        word_timestamps=True,
        beam_size=1,
        condition_on_previous_text=False,
    )

    words: list[dict[str, float | str]] = []
    for segment in segments:
        for word_info in segment.words or []:
            text = (word_info.word or "").strip()
            if not text or word_info.start is None or word_info.end is None:
                continue

            absolute_start = max(window_start, window_start + float(word_info.start))
            absolute_end = min(window_end, window_start + float(word_info.end))
            if absolute_end > absolute_start:
                words.append(
                    {
                        "word": text,
                        "start": absolute_start,
                        "end": absolute_end,
                    }
                )
    return words


def analyze_audio(wav_path: str, extract_lyrics: bool = False) -> AudioAnalysis:
    """Analyze a normalized WAV and return its beat, energy, and optional lyric data.

    The non-lyrics path is intended to meet the under-10-second analysis target.
    Whisper is only loaded and run when ``extract_lyrics`` is explicitly enabled.
    The caller persists the returned model to ``audio_analysis.json``.
    """
    path = Path(wav_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")

    import librosa
    import numpy as np

    audio, sample_rate = librosa.load(
        str(path),
        sr=_SAMPLE_RATE,
        mono=True,
    )
    if not len(audio):
        raise ValueError(f"Audio file is empty: {path}")

    duration = len(audio) / sample_rate
    best_window = _best_energy_window(audio, sample_rate, librosa, np)

    try:
        tempo, beat_frames = librosa.beat.beat_track(
            y=audio,
            sr=sample_rate,
            hop_length=_HOP_LENGTH,
        )
        tempo_values = np.asarray(tempo, dtype=float).reshape(-1)
        bpm = float(tempo_values[0]) if tempo_values.size else 0.0
        beat_times = librosa.frames_to_time(
            beat_frames,
            sr=sample_rate,
            hop_length=_HOP_LENGTH,
        )
        beats = [
            float(time)
            for time in beat_times
            if 0.0 <= float(time) < duration
        ]
        if not np.isfinite(bpm) or bpm < 0:
            bpm = 0.0
    except Exception:
        log.exception("Beat tracking failed for %s; returning no beats", path)
        bpm = 0.0
        beats = []

    words: list[dict[str, float | str]] = []
    if extract_lyrics:
        try:
            words = _extract_words(
                audio,
                sample_rate,
                best_window["start"],
                best_window["end"],
                librosa,
                np,
            )
        except Exception:
            # Keep the audio analysis usable if the optional model cannot load,
            # download, or transcribe during a demo.
            log.exception("Lyric extraction failed for %s; returning no words", path)

    return AudioAnalysis(
        duration=float(duration),
        bpm=float(bpm),
        beats=beats,
        best_window=best_window,
        words=words,
    )
