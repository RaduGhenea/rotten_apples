"""Lyrics x footage engine: line-aware alignment, spans, slots, lip-sync rule, timeline."""

import numpy as np
import pytest

from schemas import Shot, ShotsResult
from services import engine, song_map
from services.footage_map import ShotInfo
from services.song_map import SongLine, SongMap, SongWord

# --- lyric sheet --------------------------------------------------------------------


def test_sheet_sections_from_headers_and_lrc_stripped():
    sheet = song_map.parse_sheet("[Refren: INNA]\n[00:01.00]Toate nopțile,\n[Strofa 1]\nIartă-mă, dragă\n")
    assert [(ln.text, ln.section) for ln in sheet] == [("Toate nopțile", "chorus"), ("Iartă-mă dragă", "verse")]


def test_sheet_without_headers_marks_repeated_lines_as_chorus():
    sheet = song_map.parse_sheet("la la\nverse one\nla la\n")
    assert [ln.section for ln in sheet] == ["chorus", "verse", "chorus"]


def test_romanize_matches_aligner_alphabet():
    assert song_map.romanize("Plătim,") == "platim"
    assert song_map.romanize("nopţile") == song_map.romanize("nopțile") == "noptile"


# --- line-aware Viterbi on synthetic emissions --------------------------------------

VOCAB = {"<pad>": 0, **{c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz'")}}


def fake_emissions(plan):
    """plan: list of (char or None for silence, n_frames) -> log-probs (T x V)."""
    rows = []
    for ch, n in plan:
        for _ in range(n):
            p = np.full(len(VOCAB), 1e-4)
            p[VOCAB[ch] if ch else 0] = 1.0
            rows.append(np.log(p / p.sum()))
    return np.array(rows)


def align(sheet_text, plan):
    sheet = song_map.parse_sheet(sheet_text)
    lay, kept = song_map._layout(sheet, VOCAB, 0)
    path, frame_lp = song_map._viterbi(fake_emissions(plan), lay, 0)
    return song_map._lines_from_path(path, frame_lp, lay, sheet, kept, 0.02, 0.0)


def sung(word, frames_per_char=4):
    out = []
    for c in word:
        out += [(c, frames_per_char), (None, 1)]
    return out


def test_viterbi_places_lines_and_skips_instrumental_gaps():
    plan = [(None, 50)] + sung("ab") + sung("cd") + [(None, 200)] + sung("ef") + [(None, 30)]
    lines = align("ab cd\nef", plan)
    assert [ln.text for ln in lines] == ["ab cd", "ef"]
    first, second = lines
    assert first.start == pytest.approx(50 * 0.02, abs=0.05)
    assert second.start > first.end + 3.0, "the 4 s instrumental is not inside a line"
    assert [w.text for w in first.words] == ["ab", "cd"]


def test_viterbi_handles_repeated_and_skipped_lines():
    # Sheet: chorus, verse, bridge. Performance: chorus, bridge (verse skipped), chorus again.
    plan = ([(None, 20)] + sung("abc") + [(None, 60)] + sung("xyz") + [(None, 60)]
            + sung("abc") + [(None, 20)])
    lines = align("abc\nmno\nxyz", plan)
    assert [ln.text for ln in lines] == ["abc", "xyz", "abc"]


# --- spans and slots ----------------------------------------------------------------


def line(idx, text, start, dur, section="chorus"):
    words = text.split()
    step = dur / len(words)
    return SongLine(idx, text, section, start, start + dur, -0.5,
                    [SongWord(w, start + i * step, start + (i + 1) * step - 0.05) for i, w in enumerate(words)])


def song(lines, duration=60.0):
    beats = [round(0.5 * i, 3) for i in range(int(duration / 0.5))]
    return SongMap(duration=duration, lines=lines, beats=beats, energy=[0.5] * int(duration / 0.5))


def test_spans_are_complete_lines_within_limits_and_prefer_chorus():
    s = song([line(0, "one two three", 2, 3, "verse"), line(1, "four five six", 5.5, 3, "verse"),
              line(2, "la la la", 20, 3), line(3, "la la lo", 23.5, 3), line(4, "lo lo", 27, 2.5)])
    spans = engine.candidate_spans(s)
    assert spans, "at least one span"
    best = spans[0]
    assert all(ln.section == "chorus" for ln in best.lines)
    assert engine.SPAN_MIN <= best.end - best.start <= engine.SPAN_MAX


def test_beat_slots_cover_span_with_lead_and_tail():
    s = song([line(0, "a b c", 10.2, 4), line(1, "d e f", 14.6, 4)])
    span = engine.candidate_spans(s)[0]
    slots = engine.beat_slots(span, s.beats, s.duration)
    assert slots[0][0] <= span.start - 0.3 and slots[-1][1] >= span.end + 0.5
    assert all(engine.MIN_SLOT * 0.75 <= b - a <= 2.5 for a, b in slots[:-1])
    assert all(x[1] == y[0] for x, y in zip(slots, slots[1:])), "contiguous"


# --- lip-sync rule and timeline -----------------------------------------------------


def shot(sid, start, end, score=0.5, tags=("crowd",)):
    return Shot(shot_id=sid, start=start, end=end, sharpness=1, motion=1, keyframe_path="k.jpg",
                tags=list(tags), composite_score=score)


def info(sid, start, end, singing=False):
    return ShotInfo(sid, start, end, "desc", "singer" if singing else "crowd", singing, "close", "", "", 5, "qwen")


def test_singing_shots_are_only_used_in_sync():
    slots = [engine.Slot(0, 10, 11, sync_shots=["live"], sync_ok=True),
             engine.Slot(1, 11, 12, sync_shots=["live"], sync_ok=True)]
    montage = [info("crowd1", 30, 33)]
    picks, fixes = engine._validate(["singer_elsewhere", "crowd1"], slots, montage)
    assert picks == ["sync", "crowd1"]
    assert fixes and "singer_elsewhere" in fixes[0]


def test_dark_sync_footage_is_replaced():
    slots = [engine.Slot(0, 10, 11, sync_shots=["live"], sync_ok=False)]
    picks, _ = engine._validate(["sync"], slots, [info("crowd1", 30, 33)])
    assert picks == ["crowd1"]


def test_timeline_is_contiguous_and_sync_clips_play_the_same_moment():
    shots = [shot("live_a", 9, 10.5), shot("live_b", 10.5, 14), shot("crowd1", 30, 35)]
    s = song([line(0, "a b c d", 10.5, 8)])
    span = engine.Span(0, s.lines, 10.5, 18.5, 1.0, ["chorus"])
    slots = [engine.Slot(0, 10.0, 11.0, sync_shots=["live_a", "live_b"], sync_ok=True),
             engine.Slot(1, 11.0, 12.5, sync_shots=["live_b"], sync_ok=True)]
    tl = engine.build_timeline(job_id="j", template="kinetic_lyric", style_preset="cyan_pop", slots=slots,
                               picks=["sync", "crowd1"], span=span, shots=shots, quality={}, offset=0.0,
                               audio_source="source.mp4")
    assert [c.shot_id for c in tl.clips] == ["live_a", "live_b", "crowd1"]
    assert tl.clips[0].in_sec == 10.0 and tl.clips[0].out_sec == 10.5, "sync = same moment as the audio"
    assert all(a.timeline_end == pytest.approx(b.timeline_start) for a, b in zip(tl.clips, tl.clips[1:]))
    assert tl.audio.start == 10.0 and tl.audio.end == 12.5
    assert tl.lyrics[0].start == pytest.approx(0.5)
    ShotsResult(video_width=1920, video_height=1080, fps=25, shots=shots)  # shapes stay valid


def test_viterbi_keeps_a_line_when_one_word_is_not_heard():
    # "ab XYZ cd": the middle word is swallowed (crowd); the line still aligns, XYZ interpolated.
    plan = [(None, 20)] + sung("ab") + [(None, 15)] + sung("cd") + [(None, 20)]
    lines = align("ab xyz cd", plan)
    assert [ln.text for ln in lines] == ["ab xyz cd"]
    ab, xyz, cd = lines[0].words
    assert ab.end <= xyz.start < xyz.end <= cd.start


def test_sync_pieces_follow_video_order_even_if_ranked_otherwise():
    shots = [shot("late", 10.5, 14, score=0.9), shot("early", 9, 10.5, score=0.1)]
    s = song([line(0, "a b", 10.5, 2)])
    span = engine.Span(0, s.lines, 10.5, 12.5, 1.0, ["chorus"])
    slots = [engine.Slot(0, 10.0, 11.0, sync_shots=["late", "early"], sync_ok=True)]
    tl = engine.build_timeline(job_id="j", template="kinetic_lyric", style_preset="cyan_pop", slots=slots,
                               picks=["sync"], span=span, shots=shots, quality={}, offset=0.0,
                               audio_source="source.mp4")
    assert [c.shot_id for c in tl.clips] == ["early", "late"]
    assert tl.clips[0].timeline_end == pytest.approx(tl.clips[1].timeline_start)
