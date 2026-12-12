"""Kinetic lyrics style, Romanian lyric alignment, moment picking and shot variety."""

import pytest

import fixtures
from schemas import LyricLine, Shot, ShotsResult, Timeline, TimelineAudio
from services import director, lyrics_align, moment_picker, text_overlay
from services.moment_picker import Sample
from services.text_overlay import TimedWord

# --- lyrics alignment -------------------------------------------------------------


def asr(*items):
    return [{"word": w, "start": s, "end": e} for w, s, e in items]


def test_normalize_ignores_case_punctuation_and_romanian_diacritics():
    assert lyrics_align.normalize("Plătim,") == "platim"
    assert lyrics_align.normalize("ȘȚÎÂĂ") == "stiaa"


def test_align_uses_artist_spelling_and_whisper_times():
    lyrics = "Prima linie aici\nnota de plată o plătim în doi\nalt vers la final"
    heard = asr(("nota", 10.0, 10.3), ("de", 10.3, 10.4), ("plata", 10.4, 10.9),
                ("o", 11.0, 11.1), ("platim", 11.1, 11.6), ("in", 11.6, 11.7), ("doi", 11.7, 12.1))
    out = lyrics_align.align(heard, lyrics)
    assert [w["word"] for w in out] == ["nota", "de", "plată", "o", "plătim", "în", "doi"]
    assert out[2]["start"] == 10.4 and out[-1]["end"] == 12.1


def test_align_fills_words_whisper_missed():
    heard = asr(("nota", 10.0, 10.3), ("plata", 10.8, 11.2), ("platim", 11.5, 12.0))
    out = lyrics_align.align(heard, "nota de plată o plătim")
    assert [w["word"] for w in out] == ["nota", "de", "plată", "o", "plătim"]
    de = out[1]
    assert 10.3 <= de["start"] < de["end"] <= 10.8, "missed word placed inside the gap"


def test_align_returns_nothing_when_audio_does_not_match():
    heard = asr(("トーティ", 1, 2), ("の", 2, 3), ("死", 3, 4))
    assert lyrics_align.align(heard, "nota de plată o plătim în doi") == []


def test_non_latin_transcripts_are_rejected():
    assert not lyrics_align.looks_like_latin_text(asr(("トーティ", 1, 2), ("の", 2, 3)))
    assert lyrics_align.looks_like_latin_text(asr(("nota", 1, 2), ("plătim", 2, 3)))


# --- kinetic text layout ----------------------------------------------------------


def words(text, start=0.0, step=0.3):
    return [TimedWord(w, start + i * step, start + i * step + 0.25) for i, w in enumerate(text.split())]


def test_blocks_are_justified_and_limited_to_four_lines():
    blocks = text_overlay.layout_blocks(words("came out tonight for the time of your life"), total=10)
    assert len(blocks) == 1
    lines = {}
    for pw in blocks[0].words:
        lines.setdefault(pw.y, []).append(pw)
    assert 2 <= len(lines) <= text_overlay.MAX_LINES
    x0 = (text_overlay.W - text_overlay.BLOCK_WIDTH) / 2
    for line in lines.values():
        assert line[0].x == pytest.approx(x0), "first word flush left"
        if len(line) > 1:
            font = text_overlay._font(text_overlay.LYRIC_SIZE, text_overlay.LYRIC_WEIGHT)
            right = line[-1].x + font.getlength(line[-1].word.text)
            assert right == pytest.approx(x0 + text_overlay.BLOCK_WIDTH, abs=1.0), "last word flush right"


def test_pause_starts_a_new_block_and_blocks_never_overlap():
    w = words("came out tonight") + words("nota de plată", start=3.0)
    blocks = text_overlay.layout_blocks(w, total=10)
    assert len(blocks) == 2
    assert blocks[0].end <= blocks[1].words[0].word.start


def test_overlay_stream_writes_playlist_and_pngs(tmp_path):
    tl = Timeline(
        job_id="t", template="kinetic_lyrics", audio=TimelineAudio(source_file="source.mp4", start=0, end=4),
        lyrics=[LyricLine(text="nota de plată", start=0.2, end=1.5)], clips=fixtures.load_timeline().clips,
    )
    playlist = text_overlay.build_overlay_stream(tl, tmp_path, total=4.0)
    text = playlist.read_text()
    assert text.startswith("ffconcat version 1.0")
    pngs = list((tmp_path / "overlay").glob("*.png"))
    assert len(pngs) >= 4, "badge-only, then one state per revealed word"


# --- moment picking ----------------------------------------------------------------


def shot(sid, start, end, tags=("crowd",), score=0.5):
    return Shot(shot_id=sid, start=start, end=end, sharpness=1, motion=1, keyframe_path="k.jpg",
                tags=list(tags), composite_score=score)


def test_best_window_avoids_the_dark_part_of_a_shot():
    s = shot("s_000", 0, 4)
    samples = [Sample(t=t / 4, luma=10 if t < 8 else 80, score=0.0 if t < 8 else 0.9) for t in range(16)]
    windows = moment_picker.ranked_windows(s, samples, length=1.0)
    assert windows and windows[0] >= 2.0, "first window starts after the dark half"
    assert all(abs(a - b) >= 1.0 for i, a in enumerate(windows) for b in windows[i + 1:]), "no overlaps"


def test_shot_without_a_clean_window_is_flagged():
    s = shot("s_000", 0, 2)
    flicker = [Sample(t=t / 4, luma=10 if t % 3 == 0 else 80, score=0.5) for t in range(8)]
    assert not moment_picker.has_clean_window(s, flicker, length=1.0)
    assert moment_picker.has_clean_window(s, [], length=1.0), "no data -> don't judge"


# --- shot variety ------------------------------------------------------------------


def test_diversify_limits_wide_shots_and_same_look_runs():
    cands = [shot("w1", 0, 3, ("wide_stage",), 0.9), shot("w2", 3, 6, ("wide_stage",), 0.85),
             shot("c1", 6, 9, ("crowd",), 0.6), shot("a1", 9, 12, ("artist_closeup",), 0.5)]
    seq = director._diversify(["w1", "w2", "w1", "w2", "c1", "c1", "a1", "w1"], cands)
    assert sum(s.startswith("w") for s in seq) <= 2
    for a, b in zip(seq, seq[1:]):
        assert a != b
        assert not (a.startswith("w") and b.startswith("w"))


def test_untagged_shots_rank_after_tagged_ones():
    shots = ShotsResult(video_width=1920, video_height=1080, fps=30, shots=[
        shot("untagged", 0, 3, (), 0.99), shot("tagged", 3, 6, ("crowd",), 0.4)])
    assert [s.shot_id for s in director._candidates(shots, 1.0)] == ["tagged", "untagged"]


def test_kinetic_template_has_no_hook(monkeypatch):
    import config
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    tl = director.generate_timeline(fixtures.load_audio_analysis(), fixtures.load_shots(), "kinetic_lyrics")
    assert tl.overlay_hook is None


def test_letter_alignment_handles_split_and_garbled_words():
    # Real Whisper output on the live chorus of "Nota de plată".
    heard = asr(("Trata", 0.0, 0.5), ("e", 0.5, 0.6), ("multile", 0.6, 1.2), ("cu", 1.2, 1.4), ("noși", 1.4, 1.8),
                ("meșațile", 1.8, 2.5), ("Iși", 2.6, 2.9), ("om", 2.9, 3.1), ("mile", 3.1, 3.6))
    lyrics = "[Refren: INNA]\nToate nopțile, vinul și mesajele\nInsomniile\n[Strofa 1]\nIartă-mă, dragă"
    out = lyrics_align.align(heard, lyrics)
    assert [w["word"] for w in out] == ["Toate", "nopțile", "vinul", "și", "mesajele", "Insomniile"]
    assert out[-1]["start"] >= 2.5 and out[-1]["end"] == 3.6
    assert all(a["end"] <= b["start"] for a, b in zip(out, out[1:]))
