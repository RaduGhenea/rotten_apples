"""Beat / energy analysis and Whisper word-level lyric timestamps.

Features:
  - Selects the sustained highest-energy non-silent highlight window (12.5s), explicitly
    skipping dead-air intros/outros and silent dropouts.
  - Extracts word-level timestamps (`word_timestamps=True`) via `faster-whisper` ONLY on the
    selected 12.5s chorus/drop window (10x faster than transcribing the full song), storing
    absolute `words: [{word, start, end}]` in `audio_analysis.json`.
  - Known lyrics (pasted by the artist): Whisper is used only for timing and the pasted text is
    aligned to it letter by letter (services/lyrics_align.py), which works for sung Romanian
    where the raw transcript is unusable. Model and language: config.WHISPER_MODEL/LANGUAGE.
  - Missing-dependency & network-freeze resilience: wraps `faster-whisper` (and `librosa`)
    imports in `try/except ImportError` with clear actionable warnings and deterministic
    fallbacks so a machine without optional audio packages never crashes or hangs silently.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import wave
from pathlib import Path

import numpy as np

import config
from schemas import AudioAnalysis
from services import lyrics_align

log = logging.getLogger(__name__)

_WHISPER_MODEL = None
_WHISPER_UNAVAILABLE = False
_WHISPER_MODEL_LOCK = threading.Lock()

_SAMPLE_RATE = 22_050
_HOP_LENGTH = 512
_RMS_FRAME_LENGTH = 2_048
_ENERGY_WINDOW_SECONDS = 12.5
_ENERGY_WINDOW_STEP_SECONDS = 0.5
_WHISPER_SAMPLE_RATE = 16_000
_WHISPER_TIMEOUT_SECONDS = 45.0
_SILENCE_RMS_FLOOR = 1e-3


def _load_whisper_model() -> tuple[object | None, str | None]:
    """Load and cache the `faster-whisper` int8 CPU model (config.WHISPER_MODEL) safely."""
    global _WHISPER_MODEL, _WHISPER_UNAVAILABLE
    if _WHISPER_UNAVAILABLE:
        return None, "faster-whisper not installed; run pip install faster-whisper"
    if _WHISPER_MODEL is None:
        with _WHISPER_MODEL_LOCK:
            if _WHISPER_UNAVAILABLE:
                return None, "faster-whisper not installed; run pip install faster-whisper"
            if _WHISPER_MODEL is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError:
                    _WHISPER_UNAVAILABLE = True
                    msg = "faster-whisper not installed; run pip install faster-whisper"
                    log.warning(msg)
                    return None, msg
                _WHISPER_MODEL = WhisperModel(
                    config.WHISPER_MODEL,
                    device="cpu",
                    compute_type="int8",
                )
    return _WHISPER_MODEL, None


def _load_wav_fallback(path: Path, target_sr: int = _SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file using stdlib `wave` + NumPy when `librosa` is unavailable."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if sr != target_sr and len(samples) > 1:
        new_len = max(1, int(round(len(samples) * target_sr / sr)))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)
        sr = target_sr
    return samples, sr


def _compute_rms(audio: np.ndarray, sample_rate: int, librosa_mod) -> tuple[np.ndarray, np.ndarray]:
    """Return `(rms, rms_times)` via librosa or pure NumPy sliding window."""
    if librosa_mod is not None:
        rms = librosa_mod.feature.rms(
            y=audio,
            frame_length=_RMS_FRAME_LENGTH,
            hop_length=_HOP_LENGTH,
        )[0]
        rms_times = librosa_mod.frames_to_time(
            np.arange(len(rms)),
            sr=sample_rate,
            hop_length=_HOP_LENGTH,
        )
        return rms, rms_times

    if len(audio) < _RMS_FRAME_LENGTH:
        val = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
        return np.array([val], dtype=np.float32), np.array([0.0], dtype=np.float32)

    n_frames = 1 + (len(audio) - _RMS_FRAME_LENGTH) // _HOP_LENGTH
    rms = np.empty(n_frames, dtype=np.float32)
    sq = np.square(audio, dtype=np.float32)
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    starts = np.arange(n_frames) * _HOP_LENGTH
    ends = starts + _RMS_FRAME_LENGTH
    rms[:] = np.sqrt((csum[ends] - csum[starts]) / _RMS_FRAME_LENGTH)
    rms_times = (starts + _RMS_FRAME_LENGTH / 2.0) / float(sample_rate)
    return rms, rms_times


def _best_energy_window(
    audio: np.ndarray,
    sample_rate: int,
    librosa_mod,
) -> tuple[dict[str, float], list[str]]:
    """Select a sustained high-energy 12.5s window while skipping dead-air intros/outros."""
    warnings: list[str] = []
    duration = len(audio) / sample_rate
    window_length = min(_ENERGY_WINDOW_SECONDS, duration)
    rms, rms_times = _compute_rms(audio, sample_rate, librosa_mod)

    if not len(rms):
        return {"start": 0.0, "end": float(window_length), "energy_score": 0.0}, ["Audio track has zero RMS frames."]

    p90 = float(np.percentile(rms, 90))
    active_floor = max(_SILENCE_RMS_FLOOR, 0.15 * p90)

    # Trim dead-air intro and outro bounds when choosing candidate windows
    active_idx = np.flatnonzero(rms >= active_floor)
    if len(active_idx) > 0:
        active_start = max(0.0, float(rms_times[int(active_idx[0])]) - 0.1)
        active_end = min(duration, float(rms_times[int(active_idx[-1])]) + 0.25)
    else:
        active_start, active_end = 0.0, duration
        warnings.append("Audio track has very low RMS energy (near-silent).")

    if active_end - active_start >= window_length:
        search_lo = active_start
        search_hi = max(search_lo, active_end - window_length)
    else:
        search_lo = 0.0
        search_hi = max(0.0, duration - window_length)

    starts = [float(s) for s in np.arange(search_lo, search_hi, _ENERGY_WINDOW_STEP_SECONDS)]
    if not starts or starts[-1] < search_hi:
        starts.append(float(search_hi))

    best_start = starts[0]
    best_score = -1e9
    best_mean_energy = 0.0

    for start in starts:
        end = min(start + window_length, duration)
        first_frame = int(np.searchsorted(rms_times, start, side="left"))
        after_last_frame = int(np.searchsorted(rms_times, end, side="left"))
        window_rms = rms[first_frame:after_last_frame]
        if not len(window_rms):
            continue
        mean_energy = float(np.mean(window_rms))
        silent_ratio = float(np.mean(window_rms < _SILENCE_RMS_FLOOR))
        # Penalize windows containing silent dropouts so the chosen highlight is continuous
        score = mean_energy * (1.0 - 0.85 * silent_ratio)
        if score > best_score:
            best_score = score
            best_start = start
            best_mean_energy = mean_energy

    # Normalize energy_score relative to track peak so ordinary tracks produce meaningful [0, 1] scores
    norm_denom = max(p90 * 1.15, 1e-4)
    norm_score = float(np.clip(best_mean_energy / norm_denom if p90 > _SILENCE_RMS_FLOOR else best_mean_energy, 0.0, 1.0))

    return (
        {
            "start": round(float(best_start), 3),
            "end": round(float(min(best_start + window_length, duration)), 3),
            "energy_score": round(norm_score, 4),
        },
        warnings,
    )


def _numpy_beats_fallback(audio: np.ndarray, sample_rate: int, duration: float) -> tuple[float, list[float]]:
    """Pure-NumPy onset-envelope beat estimation used only if `librosa` is missing."""
    rms, rms_times = _compute_rms(audio, sample_rate, None)
    if len(rms) < 8:
        return 120.0, [round(t, 3) for t in np.arange(0.0, duration, 0.5) if t < duration]

    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    onset = onset - float(np.mean(onset))
    fps_env = sample_rate / float(_HOP_LENGTH)
    min_lag = max(1, int(round(fps_env * 60.0 / 180.0)))  # 180 BPM
    max_lag = min(len(onset) - 1, int(round(fps_env * 60.0 / 75.0)))  # 75 BPM

    if max_lag > min_lag:
        ac = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]
        best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
        period = best_lag / fps_env
        bpm = round(60.0 / period, 2)
    else:
        bpm = 120.0
        period = 0.5

    # Align phase to strongest onset in first beat period
    step_frames = max(1, int(round(period * fps_env)))
    phase_frame = int(np.argmax(onset[: min(len(onset), step_frames)]))
    phase_sec = float(rms_times[phase_frame]) if phase_frame < len(rms_times) else 0.0
    beats = [round(float(t), 3) for t in np.arange(phase_sec, duration, period) if 0.0 <= t < duration]
    return float(bpm), beats


def _resample_audio(window_audio: np.ndarray, orig_sr: int, target_sr: int, librosa_mod) -> np.ndarray:
    if orig_sr == target_sr:
        return np.asarray(window_audio, dtype=np.float32)
    if librosa_mod is not None:
        return np.asarray(
            librosa_mod.resample(window_audio, orig_sr=orig_sr, target_sr=target_sr),
            dtype=np.float32,
        )
    new_len = max(1, int(round(len(window_audio) * target_sr / orig_sr)))
    x_old = np.linspace(0.0, 1.0, num=len(window_audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, window_audio).astype(np.float32)


def _extract_words(
    audio: np.ndarray,
    sample_rate: int,
    window_start: float,
    window_end: float,
    librosa_mod,
    lyrics_text: str | None = None,
) -> tuple[list[dict[str, float | str]], str | None]:
    """Transcribe ONLY the selected highlight window (`word_timestamps=True`) with timeout guard."""
    start_sample = max(0, int(round(window_start * sample_rate)))
    end_sample = min(len(audio), int(round(window_end * sample_rate)))
    window_audio = audio[start_sample:end_sample]
    if not len(window_audio):
        return [], None

    whisper_audio = _resample_audio(window_audio, sample_rate, _WHISPER_SAMPLE_RATE, librosa_mod)

    def _run_whisper() -> tuple[list[dict[str, float | str]], str | None]:
        model, err = _load_whisper_model()
        if model is None:
            return [], err

        segments, info = model.transcribe(
            whisper_audio,
            word_timestamps=True,
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=False,
            # Forcing the language stops Whisper "detecting" e.g. Japanese on a Romanian live mix.
            # (No initial_prompt with the lyrics: on a live mix it made Whisper hallucinate more.)
            language=config.WHISPER_LANGUAGE or None,
        )
        lang_prob = float(getattr(info, "language_probability", 1.0) or 0.0)
        extracted: list[dict[str, float | str]] = []
        for segment in segments:
            if getattr(segment, "no_speech_prob", 0.0) > 0.85:
                continue
            for word_info in segment.words or []:
                text = (word_info.word or "").strip()
                if not text or word_info.start is None or word_info.end is None:
                    continue
                # Guard against low-confidence CJK/non-Latin hallucinations on loud concert drums
                # that would render as missing-glyph boxes in Latin display fonts.
                if lang_prob < 0.65 and not any(
                    ("a" <= ch.lower() <= "z") or ("\u00c0" <= ch <= "\u024f") for ch in text
                ):
                    continue
                absolute_start = round(max(window_start, window_start + float(word_info.start)), 3)
                absolute_end = round(min(window_end, window_start + float(word_info.end)), 3)
                if absolute_end > absolute_start:
                    extracted.append(
                        {
                            "word": text,
                            "start": absolute_start,
                            "end": absolute_end,
                        }
                    )
        if lyrics_text and lyrics_text.strip():
            # Whisper only times the words; the text shown is the artist's pasted lyrics.
            aligned = lyrics_align.align(extracted, lyrics_text)
            if not aligned:
                return [], "Pasted lyrics did not match the audio; using beat-synced kinetic phrases"
            return aligned, None
        if not lyrics_align.looks_like_latin_text(extracted):
            return [], "Transcript looked like the wrong language; using beat-synced kinetic phrases"
        return extracted, None

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(_run_whisper)
    try:
        return future.result(timeout=_WHISPER_TIMEOUT_SECONDS)
    except concurrent.futures.TimeoutError:
        msg = f"faster-whisper timed out after {_WHISPER_TIMEOUT_SECONDS:.0f}s; falling back to beat-synced kinetic phrases"
        log.warning(msg)
        return [], msg
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def analyze_audio(wav_path: str, extract_lyrics: bool = True, lyrics_text: str | None = None) -> AudioAnalysis:
    """Analyze a normalized WAV and return beat, non-silent highlight window, and word timestamps."""
    path = Path(wav_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")

    warnings: list[str] = []
    librosa_mod = None
    try:
        import librosa as _librosa

        librosa_mod = _librosa
    except ImportError:
        msg = "librosa not installed; using NumPy WAV fallback (run pip install librosa)"
        log.warning(msg)
        warnings.append(msg)

    if librosa_mod is not None:
        from services import audio_io  # decoded once, shared with song_map / av_sync

        audio, sample_rate = audio_io.load(path, sr=_SAMPLE_RATE, mono=True)
        audio = np.asarray(audio, dtype=np.float32)
    else:
        audio, sample_rate = _load_wav_fallback(path, target_sr=_SAMPLE_RATE)

    if not len(audio):
        raise ValueError(f"Audio file is empty: {path}")

    duration = len(audio) / sample_rate
    best_window, win_warnings = _best_energy_window(audio, sample_rate, librosa_mod)
    warnings.extend(win_warnings)

    if librosa_mod is not None:
        try:
            tempo, beat_frames = librosa_mod.beat.beat_track(
                y=audio,
                sr=sample_rate,
                hop_length=_HOP_LENGTH,
            )
            tempo_values = np.asarray(tempo, dtype=float).reshape(-1)
            bpm = float(tempo_values[0]) if tempo_values.size else 0.0
            beat_times = librosa_mod.frames_to_time(
                beat_frames,
                sr=sample_rate,
                hop_length=_HOP_LENGTH,
            )
            beats = [round(float(t), 3) for t in beat_times if 0.0 <= float(t) < duration]
            if not np.isfinite(bpm) or bpm < 0:
                bpm = 0.0
        except Exception as exc:
            log.warning("librosa beat tracking failed for %s (%s); using NumPy onset fallback", path, exc)
            bpm, beats = _numpy_beats_fallback(audio, sample_rate, duration)
    else:
        bpm, beats = _numpy_beats_fallback(audio, sample_rate, duration)

    words: list[dict[str, float | str]] = []
    if extract_lyrics:
        try:
            words, whisper_warn = _extract_words(
                audio,
                sample_rate,
                best_window["start"],
                best_window["end"],
                librosa_mod,
                lyrics_text,
            )
            if whisper_warn:
                warnings.append(whisper_warn)
        except ImportError:
            msg = "faster-whisper not installed; run pip install faster-whisper"
            log.warning(msg)
            warnings.append(msg)
        except Exception as exc:
            msg = f"faster-whisper transcription failed ({exc}); using beat-synced kinetic fallback"
            log.warning(msg)
            warnings.append(msg)

    return AudioAnalysis(
        duration=round(float(duration), 3),
        bpm=round(float(bpm), 2),
        beats=beats,
        best_window=best_window,
        words=words,
        warnings=warnings,
    )
