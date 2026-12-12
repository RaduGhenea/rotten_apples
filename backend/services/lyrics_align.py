"""Align known lyrics to Whisper word timings ("forced alignment lite"). Owner: Dev 3.

Transcribing sung Romanian from a live concert mix is unreliable even for bigger Whisper
models, but *timing* words is much easier when we already know the text. Whisper hears
"Iși om mile" for "Insomniile": wrong words, right sounds. So when the artist pastes lyrics:

  1. Whisper transcribes the chosen audio window (language forced), giving rough words with
     timestamps; each letter gets a time inside its word.
  2. The letters of the transcript and of the lyrics (lowercase, no diacritics/punctuation/
     spaces) are aligned with a local (Smith-Waterman) alignment, so split, merged and
     misspelled words still line up. Unmatched stretches of the transcript (e.g. the chorus
     sung once more) are aligned again on their own.
  3. Each lyric word takes the time span of the transcript letters aligned to it; words with
     no aligned letters are spread over the gap. The text shown is the artist's spelling.

If too little matches, we return no words: no lyrics beats wrong lyrics in a demo.
No new dependencies: pure Python + faster-whisper, which the project already uses.
"""

from __future__ import annotations

import re
import unicodedata

MATCH, MISMATCH, GAP = 2.0, -1.0, -1.0
MIN_MATCHED_CHARS = 10  # per aligned region
MIN_IDENTITY = 0.5  # matched letters / aligned transcript letters in a region
MIN_REGION_CHARS = 10  # leftover transcript shorter than this isn't re-aligned
MIN_REGION_WORDS = 2  # a lone matched word is usually a coincidence
MIN_EDGE_CONFIDENCE = 0.6  # region edges drift ("Trata" -> "Iartă-mă"): trim weak first/last words


def normalize(token: str) -> str:
    """Lowercase, strip diacritics and punctuation: 'Plătim,' -> 'platim'."""
    decomposed = unicodedata.normalize("NFKD", token.lower())
    no_marks = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[^\w]+", "", no_marks)


def lyric_tokens(lyrics_text: str) -> list[str]:
    """Display words from pasted lyrics: whitespace-split, edge punctuation removed.

    Section headers as lyric sites paste them ("[Refren: INNA]") are not sung: dropped."""
    sung = re.sub(r"\[[^\]]*\]", " ", lyrics_text)
    words = []
    for raw in sung.split():
        word = raw.strip(".,;:!?\"'()[]«»„“”…-—")
        if normalize(word):
            words.append(word)
    return words


def _letters(tokens: list[str]) -> tuple[str, list[int]]:
    """Concatenate normalized tokens; also return the token index of every letter."""
    chars, owner = [], []
    for i, tok in enumerate(tokens):
        for c in normalize(tok):
            chars.append(c)
            owner.append(i)
    return "".join(chars), owner


def _local_alignment(a: str, b: str) -> tuple[list[tuple[int, int]], int, int, int]:
    """Smith-Waterman over letters. Returns (pairs of aligned positions incl. mismatches,
    matched letter count, a_start, a_end) of the best local alignment."""
    n, m = len(a), len(b)
    prev = [0.0] * (m + 1)
    moves = [bytearray(m + 1) for _ in range(n + 1)]  # 0 stop, 1 diag, 2 up (skip a), 3 left (skip b)
    best, best_pos = 0.0, (0, 0)
    for i in range(1, n + 1):
        cur = [0.0] * (m + 1)
        ai, row = a[i - 1], moves[i]
        for j in range(1, m + 1):
            diag = prev[j - 1] + (MATCH if ai == b[j - 1] else MISMATCH)
            up = prev[j] + GAP
            left = cur[j - 1] + GAP
            v = diag if diag >= up and diag >= left else up if up >= left else left
            if v <= 0.0:
                continue
            cur[j] = v
            row[j] = 1 if v == diag else 2 if v == up else 3
            if v > best:
                best, best_pos = v, (i, j)
        prev = cur
    pairs, matched = [], 0
    i, j = best_pos
    end_i = i
    while i > 0 and j > 0 and moves[i][j]:
        mv = moves[i][j]
        if mv == 1:
            pairs.append((i - 1, j - 1))
            matched += a[i - 1] == b[j - 1]
            i, j = i - 1, j - 1
        elif mv == 2:
            i -= 1
        else:
            j -= 1
    return pairs[::-1], matched, i, end_i


def _letter_times(asr: list[dict], owner: list[int]) -> list[tuple[float, float]]:
    """Spread each transcript word's duration evenly over its letters."""
    counts: dict[int, int] = {}
    for o in owner:
        counts[o] = counts.get(o, 0) + 1
    seen: dict[int, int] = {}
    out = []
    for o in owner:
        k = seen.get(o, 0)
        seen[o] = k + 1
        st, en = float(asr[o]["start"]), float(asr[o]["end"])
        step = max(en - st, 0.0) / counts[o]
        out.append((st + k * step, st + (k + 1) * step))
    return out


def _align_region(a: str, a_off: int, b: str, b_owner: list[int], times, lyrics, out: list[dict]) -> None:
    """Align transcript letters a (starting at a_off) to the lyrics; recurse on leftovers."""
    if len(a) < MIN_REGION_CHARS:
        return
    pairs, matched, a0, a1 = _local_alignment(a, b)
    if matched < MIN_MATCHED_CHARS or matched < MIN_IDENTITY * max(1, a1 - a0):
        return
    spans: dict[int, list[float]] = {}
    hits: dict[int, int] = {}
    for ai, bj in pairs:
        st, en = times[a_off + ai]
        w = b_owner[bj]
        hits[w] = hits.get(w, 0) + (a[ai] == b[bj])
        if w in spans:
            spans[w][0], spans[w][1] = min(spans[w][0], st), max(spans[w][1], en)
        else:
            spans[w] = [st, en]

    def confident(w: int) -> bool:
        return hits[w] >= MIN_EDGE_CONFIDENCE * len(normalize(lyrics[w]))

    edges = sorted(spans)
    while edges and not confident(edges[0]):
        edges.pop(0)
    while edges and not confident(edges[-1]):
        edges.pop()
    if not edges:
        return
    first, last = edges[0], edges[-1]
    spans = {w: v for w, v in spans.items() if first <= w <= last}
    if last - first + 1 < MIN_REGION_WORDS:
        return
    region: list[dict] = []
    j = first
    while j <= last:
        if j in spans:
            region.append({"word": lyrics[j], "start": spans[j][0], "end": spans[j][1]})
            j += 1
            continue
        k = j
        while k not in spans:
            k += 1
        gap_start, gap_end = region[-1]["end"], max(spans[k][0], region[-1]["end"])
        run = lyrics[j:k]
        total = sum(len(t) for t in run)
        cursor = gap_start
        for t in run:
            dur = (gap_end - gap_start) * len(t) / total
            region.append({"word": t, "start": cursor, "end": cursor + dur})
            cursor += dur
        j = k
    out.extend(region)
    _align_region(a[:a0], a_off, b, b_owner, times, lyrics, out)
    _align_region(a[a1:], a_off + a1, b, b_owner, times, lyrics, out)


def align(asr_words: list[dict], lyrics_text: str) -> list[dict]:
    """asr_words: [{"word", "start", "end"}] (absolute seconds). Returns the same shape, with the
    artist's lyric text, covering what Whisper heard. [] if alignment fails."""
    lyrics = lyric_tokens(lyrics_text)
    asr = [w for w in asr_words if normalize(str(w.get("word", "")))]
    if not lyrics or not asr:
        return []
    a, a_owner = _letters([str(w["word"]) for w in asr])
    b, b_owner = _letters(lyrics)
    times = _letter_times(asr, a_owner)
    out: list[dict] = []
    _align_region(a, 0, b, b_owner, times, lyrics, out)
    out.sort(key=lambda w: w["start"])
    # Monotonic, non-overlapping, never zero-length.
    cleaned: list[dict] = []
    for w in out:
        st = max(w["start"], cleaned[-1]["end"]) if cleaned else w["start"]
        en = max(w["end"], st + 0.05)
        cleaned.append({"word": w["word"], "start": round(st, 3), "end": round(en, 3)})
    return cleaned


_NON_LATIN = re.compile(r"[^\u0000-ɏḀ-ỿ\s]")


def looks_like_latin_text(words: list[dict], max_bad_share: float = 0.2) -> bool:
    """Guard for transcripts without pasted lyrics: reject output that is mostly non-Latin script
    (e.g. Whisper hallucinating Japanese on a Romanian live mix)."""
    if not words:
        return False
    bad = sum(bool(_NON_LATIN.search(str(w.get("word", "")))) for w in words)
    return bad <= max_bad_share * len(words)
