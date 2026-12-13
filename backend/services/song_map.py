"""Song map: where every lyric line and word is sung, plus sections, beats and energy.

Input: the job's audio.wav (song clock) and the full lyrics text the artist provided.

Lyric timing uses CTC forced alignment with Meta's MMS aligner model (wav2vec2, 1100+
languages, romanized characters): the model gives, for every 20 ms frame, how likely each
character is; we then find the most likely way the known text is laid over the frames.
Unlike speech recognition it never has to guess the words, so it holds up on sung
Romanian in a live mix.

A live performance doesn't follow the lyric sheet exactly (repeated choruses, skipped
verses, talking, instrumental breaks), so the alignment is *line-aware*:
  - inside a line: normal CTC (characters in order, blanks between them); a word can be
    skipped at a cost (live vocals swallow words), its timing is then interpolated;
  - between lines: a "gap" state absorbs non-lyric audio, and any line can follow any line
    (a jump penalty prefers the next line of the sheet, but repeats and skips are allowed);
  - every placed line gets a confidence; weak lines are dropped.

Output: SongMap (see dataclasses below), cached as {job_dir}/song_map.json.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from services.system_resources import is_device_failure, torch_device

log = logging.getLogger("clipper.song_map")

MMS_MODEL_ID = "MahmoudAshraf/mms-300m-1130-forced-aligner"
# A local copy of the model (config + model.safetensors) is used when present: handy on slow
# networks, where a resumable download (curl -C -) is more reliable than the Hub client.
MMS_MODEL_DIR = Path(os.getenv("MMS_MODEL_DIR", Path.home() / ".cache/afterglow-models/mms-300m-1130-forced-aligner"))
SAMPLE_RATE = 16_000
CHUNK_SEC = 30.0
CHUNK_CONTEXT_SEC = 2.0

# Line-aware Viterbi penalties (log-prob units; one frame = 20 ms).
JUMP_PENALTY = 6.0  # any line -> any other line that isn't the next one (repeat / skip)
INLINE_BLANK_PENALTY = 0.03  # per frame of silence *inside* a line (stops lines spanning breaks)
GAP_BLANK_BONUS = 0.0  # gap state emits the blank probability (+ this)
# Reward per frame spent on a letter: sung letters are only slightly more likely than silence,
# so without it "nothing sung" wins over a faint but consistent chorus. Tuned on a live
# Romanian concert (verses, pre-chorus and all chorus repeats found, no false lines).
CHAR_BONUS = 2.5
WORD_SKIP_PENALTY = 3.0  # skip one word of a line (crowd-sung, mumbled, ad-libbed)
CHAR_SKIP_PENALTY = 1.0  # drop one letter (sung vowels and slurred consonants go missing)
MIN_WORDS_HEARD = 0.5  # share of a line's words that must be aligned for the line to count
MIN_CHARS_HEARD = 0.45  # share of a line's letters actually aligned (not skipped)
MIN_LINE_CONFIDENCE = -2.2  # mean log-prob of a line's characters; below = not really sung
MAX_SEC_PER_CHAR = 0.3  # a line stretched slower than this is a mis-alignment

_SECTION_RE = re.compile(r"^\s*\[([^\]]*)\]\s*$")
_SECTION_WORDS = {
    "chorus": ("refren", "chorus", "hook"),
    "pre_chorus": ("pre-refren", "pre refren", "pre-chorus", "prechorus"),
    "bridge": ("punte", "bridge"),
    "verse": ("strofa", "strofă", "verse", "vers"),
    "intro": ("intro",),
    "outro": ("outro",),
}


# --- data ---------------------------------------------------------------------------


@dataclass
class SongWord:
    text: str  # artist's spelling
    start: float  # song seconds
    end: float


@dataclass
class SongLine:
    index: int  # line number in the lyric sheet (repeats share the index)
    text: str
    section: str  # chorus / verse / pre_chorus / bridge / intro / outro / unknown
    start: float
    end: float
    confidence: float
    words: list[SongWord] = field(default_factory=list)
    repeats: bool = False  # unlabelled chorus found by the repeat heuristic (see mark_repeats)


@dataclass
class SongMap:
    duration: float
    lines: list[SongLine]  # in song order, possibly repeating sheet lines
    beats: list[float]
    energy: list[float]  # normalized 0..1 RMS, one value per ENERGY_STEP seconds
    energy_step: float = 0.5
    aligner: str = MMS_MODEL_ID

    def energy_between(self, a: float, b: float) -> float:
        i0, i1 = int(a / self.energy_step), max(int(a / self.energy_step) + 1, int(b / self.energy_step))
        vals = self.energy[i0:i1]
        return float(np.mean(vals)) if vals else 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, text: str) -> SongMap:
        raw = json.loads(text)
        lines = [SongLine(**{**ln, "words": [SongWord(**w) for w in ln["words"]]}) for ln in raw.pop("lines")]
        return cls(lines=lines, **raw)


# --- lyric sheet parsing ------------------------------------------------------------


@dataclass
class SheetLine:
    index: int
    text: str
    section: str
    words: list[str]
    repeats: bool = False
    # Line without its parenthetical ad-libs, normalised: "orient (skrr, skrr)" and "orient"
    # are the same chorus line (the ad-lib words stay in `words` / `text`, sung or not).
    key: str = ""


_ADLIB_RE = re.compile(r"\([^)]*\)?")


def line_key(raw: str) -> str:
    """Normalised line without parenthetical ad-libs ("(skrr, skrr)", "(uh)", "(yeah)"); a line
    made only of ad-libs keeps them (it is its own thing, e.g. a "(yeah)" interjection)."""
    key = _norm_line(_ADLIB_RE.sub(" ", raw))
    return key or _norm_line(raw)


def _section_of(header: str) -> str:
    h = header.lower()
    for name in ("pre_chorus", "chorus", "bridge", "verse", "intro", "outro"):  # pre_chorus before chorus
        if any(w in h for w in _SECTION_WORDS[name]):
            return name
    return "unknown"


def _norm_line(text: str) -> str:
    return " ".join(romanize(w) for w in text.split())


def parse_sheet(lyrics_text: str) -> list[SheetLine]:
    """Lyric lines with their section. Headers like "[Refren: INNA]" set the section; LRC
    timestamps ("[00:12.50]") are stripped. Without headers, repeated lines count as chorus."""
    lines: list[SheetLine] = []
    section = "unknown"
    for raw in lyrics_text.splitlines():
        m = _SECTION_RE.match(raw)
        if m:
            section = _section_of(m.group(1))
            continue
        text = re.sub(r"\[[^\]]*\]", " ", raw).strip()
        words = [w.strip(".,;:!?\"'()«»„“”…") for w in text.split()]
        words = [w for w in words if romanize(w)]
        if words:
            lines.append(SheetLine(len(lines), " ".join(words), section, words, key=line_key(text)))
    mark_repeats(lines)
    if all(ln.section == "unknown" for ln in lines):
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln.key] = counts.get(ln.key, 0) + 1
        for ln in lines:
            ln.section = "chorus" if counts[ln.key] > 1 else "verse"
    return lines


REPEAT_LINE_MIN = 3  # a single line sung this many times or more is a hook


def mark_repeats(lines: list[SheetLine]) -> None:
    """Chorus hooks in lines without a section header (section "unknown").

    Lines are compared normalised (lowercase, no diacritics or punctuation) and without
    parenthetical ad-libs, so "orient (skrr, skrr)" repeats "orient". Line i is a hook
    when the consecutive pair (line i, line i+1) occurs again elsewhere in the sheet (a
    repeated 2-line block: the second line is a hook too), or when the line on its own
    occurs REPEAT_LINE_MIN+ times. Lines under an explicit header (verse, pre-chorus, ...)
    keep their header's meaning and are never flagged."""
    norm = [ln.key or _norm_line(ln.text) for ln in lines]
    pairs: dict[tuple[str, str], list[int]] = {}
    for i in range(len(norm) - 1):
        pairs.setdefault((norm[i], norm[i + 1]), []).append(i)
    counts: dict[str, int] = {}
    for n in norm:
        counts[n] = counts.get(n, 0) + 1
    flagged = [counts[n] >= REPEAT_LINE_MIN for n in norm]
    for starts in pairs.values():
        # the pair must occur at least twice without the two occurrences sharing a line
        # ("a a a" is one line repeated, not a repeated pair)
        if len(starts) >= 2 and starts[-1] - starts[0] >= 2:
            for i in starts:
                flagged[i] = flagged[i + 1] = True
    for ln, flag in zip(lines, flagged):
        ln.repeats = flag and ln.section == "unknown"


def romanize(word: str) -> str:
    """'Plătim,' -> 'platim' (lowercase ASCII letters + apostrophe, as the MMS aligner expects)."""
    decomposed = unicodedata.normalize("NFKD", word.lower())
    ascii_only = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[^a-z']", "", ascii_only)


# --- acoustic model -----------------------------------------------------------------


_MODEL = None
_MODEL_LOCK = threading.Lock()


def _load_model():
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            from transformers import AutoModelForCTC, AutoTokenizer

            source = str(MMS_MODEL_DIR) if (MMS_MODEL_DIR / "model.safetensors").is_file() else MMS_MODEL_ID
            tokenizer = AutoTokenizer.from_pretrained(source)
            model = AutoModelForCTC.from_pretrained(source).eval()
            device = torch_device()  # cuda > mps > cpu
            try:
                model = model.to(device)
            except Exception as exc:  # noqa: BLE001 - fall back to CPU on any GPU problem
                log.warning("MMS aligner cannot use %s (%s); using the CPU", device, exc)
                device = "cpu"
                model = model.to(device)
            _MODEL = (model, tokenizer, device)
    return _MODEL


def emissions(audio: np.ndarray) -> tuple[np.ndarray, dict[str, int], int, float]:
    """Per-frame log-probabilities (T x V), the character vocabulary, blank id, frame seconds."""
    import torch

    global _MODEL

    model, tokenizer, device = _load_model()
    vocab = tokenizer.get_vocab()
    # The MMS aligner has a dedicated "<blank>" (id 0) separate from "<pad>" (id 1).
    blank_id = vocab.get("<blank>", tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    audio = (audio - audio.mean()) / (audio.std() + 1e-7)  # wav2vec2 expects zero-mean unit-var

    chunk, ctx = int(CHUNK_SEC * SAMPLE_RATE), int(CHUNK_CONTEXT_SEC * SAMPLE_RATE)
    parts: list[np.ndarray] = []
    frame_sec = None
    for start in range(0, len(audio), chunk):
        a0, a1 = max(0, start - ctx), min(len(audio), start + chunk + ctx)
        x = torch.from_numpy(audio[a0:a1].astype(np.float32))[None]
        try:
            with torch.inference_mode():
                logits = model(x.to(device)).logits[0].float()
        except Exception as exc:  # noqa: BLE001 - GPU out of memory / missing CUDA libs: CPU
            if device == "cpu" or not is_device_failure(exc):
                raise
            log.warning("MMS aligner failed on %s (%s); continuing on the CPU", device, exc)
            if device == "cuda":
                torch.cuda.empty_cache()
            device = "cpu"
            model = model.to(device)
            with _MODEL_LOCK:
                _MODEL = (model, tokenizer, device)
            with torch.inference_mode():
                logits = model(x).logits[0].float()
        lp = torch.log_softmax(logits, dim=-1).cpu().numpy()
        if frame_sec is None:
            frame_sec = (a1 - a0) / SAMPLE_RATE / lp.shape[0]
        # keep only the frames that belong to [start, start + chunk)
        f0 = int(round((start - a0) / SAMPLE_RATE / frame_sec))
        f1 = f0 + int(round((min(len(audio), start + chunk) - start) / SAMPLE_RATE / frame_sec))
        parts.append(lp[f0:f1])
    return np.concatenate(parts), vocab, blank_id, float(frame_sec or 0.02)


# --- line-aware CTC Viterbi -----------------------------------------------------------


@dataclass
class _Layout:
    tokens: np.ndarray  # token id per state (blank states = blank id)
    is_blank: np.ndarray
    line_of: np.ndarray  # line index per state
    word_of: np.ndarray  # word index (within line) per state, -1 for blanks
    can_skip: np.ndarray  # s-2 -> s allowed
    line_first: np.ndarray  # first state of each line
    line_last: np.ndarray  # last state of each line (final blank)
    word_skip_src: np.ndarray  # state reachable by skipping the previous word (-1 = none)
    can_skip_char: np.ndarray  # s-4 -> s allowed (char state skipping the previous letter)


def _layout(sheet: list[SheetLine], vocab: dict[str, int], blank_id: int) -> tuple[_Layout, list[list[str]]]:
    tokens, is_blank, line_of, word_of = [], [], [], []
    firsts, lasts, kept_words = [], [], []
    skip_pairs: list[tuple[int, int]] = []  # (to, from): entry blank of word k <- entry blank of word k-1
    for li, ln in enumerate(sheet):
        firsts.append(len(tokens))
        words = []
        prev_entry = None
        for w in ln.words:
            chars = [c for c in romanize(w) if c in vocab]
            if not chars:
                continue
            words.append(w)
            if prev_entry is not None:
                skip_pairs.append((len(tokens), prev_entry))
            prev_entry = len(tokens)  # the blank before this word's first character
            for c in chars:
                tokens += [blank_id, vocab[c]]
                is_blank += [True, False]
                line_of += [li, li]
                word_of += [-1, len(words) - 1]
        if prev_entry is not None:
            skip_pairs.append((len(tokens), prev_entry))  # skip the last word
        tokens.append(blank_id)
        is_blank.append(True)
        line_of.append(li)
        word_of.append(-1)
        lasts.append(len(tokens) - 1)
        kept_words.append(words)
    tokens_a = np.array(tokens)
    blank_a = np.array(is_blank)
    can_skip = np.zeros(len(tokens), dtype=bool)
    for s in range(2, len(tokens)):
        same_line = line_of[s] == line_of[s - 2]
        can_skip[s] = same_line and not blank_a[s] and tokens_a[s] != tokens_a[s - 2]
    can_skip_char = np.zeros(len(tokens), dtype=bool)
    for st in range(4, len(tokens)):
        can_skip_char[st] = (not blank_a[st]) and line_of[st] == line_of[st - 4]
    word_skip_src = np.full(len(tokens), -1)
    for to, frm in skip_pairs:
        word_skip_src[to] = frm
    return (
        _Layout(tokens_a, blank_a, np.array(line_of), np.array(word_of), can_skip, np.array(firsts),
                np.array(lasts), word_skip_src, can_skip_char),
        kept_words,
    )


def _viterbi(lp: np.ndarray, lay: _Layout, blank_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Best path through lines + gaps. Returns per-frame state (-1-g for gap g) and the
    per-frame log-prob of the emitted symbol."""
    T, S = lp.shape[0], len(lay.tokens)
    L = len(lay.line_first)
    NEG = -1e9
    first_of_state = np.zeros(S, dtype=bool)
    first_of_state[lay.line_first] = True
    first_of_state[lay.line_first + 1] = True  # first char of the line (line_first is its blank)
    line_entry_idx = lay.line_of  # which line's entry score feeds a first state
    inline_pen = np.where(lay.is_blank, INLINE_BLANK_PENALTY, 0.0)
    inline_pen[lay.line_first] = 0.0
    inline_pen[lay.line_last] = 0.0

    char_bonus = np.where(lay.is_blank, 0.0, CHAR_BONUS)
    has_skip = lay.word_skip_src >= 0
    skip_from = np.maximum(lay.word_skip_src, 0)
    # back-pointer codes: 0 stay, 1 from s-1, 2 from s-2, 3 entry, 4 word skip, 5 letter skip
    bp = np.zeros((T, S), dtype=np.int8)
    # line entry source per (t, line): -1-g = from gap g, >=0 = from end state of that line
    entry_src = np.zeros((T, L), dtype=np.int32)
    gap_bp = np.zeros((T, L + 1), dtype=np.int32)  # -1 stay, else source line index (via its end)

    score = np.full(S, NEG)
    gap = np.full(L + 1, NEG)  # gap g sits *before* line g (gap L = after the last line)
    gap[0] = lp[0, blank_id]
    # allow starting directly in any line (with the jump penalty, line 0 free)
    start_bonus = np.full(L, -JUMP_PENALTY)
    start_bonus[0] = 0.0
    emit0 = lp[0, lay.tokens] - inline_pen
    score[lay.line_first] = start_bonus + emit0[lay.line_first]
    score[lay.line_first + 1] = start_bonus + emit0[lay.line_first + 1]
    bp[0, :] = 3
    entry_src[0, :] = -1

    ends = lay.line_last
    for t in range(1, T):
        emit = lp[t, lay.tokens] - inline_pen + char_bonus
        stay = score
        prev1 = np.concatenate(([NEG], score[:-1]))
        prev1[lay.line_first] = NEG  # no transitions across lines
        prev2 = np.concatenate(([NEG, NEG], score[:-2]))
        prev2[~lay.can_skip] = NEG

        # line exit score: final blank or last char of each line
        end_scores = np.maximum(score[ends], score[ends - 1])
        best_end_line = int(np.argmax(end_scores))
        best_end = end_scores[best_end_line]
        # entry into line j: from gap j (before it), from end of line j-1, or a jump
        seq_from_prev = np.concatenate(([NEG], end_scores[:-1]))
        cand = np.stack([gap[:L], seq_from_prev, np.full(L, best_end - JUMP_PENALTY)])
        which = np.argmax(cand, axis=0)
        entry = cand[which, np.arange(L)]
        src = np.where(which == 0, -1 - np.arange(L), np.where(which == 1, np.arange(L) - 1, best_end_line))

        entry_s = np.full(S, NEG)
        entry_s[first_of_state] = entry[line_entry_idx[first_of_state]]

        word_skip = np.where(has_skip, score[skip_from] - WORD_SKIP_PENALTY, NEG)
        prev4 = np.concatenate(([NEG] * 4, score[:-4])) - CHAR_SKIP_PENALTY
        prev4[~lay.can_skip_char] = NEG

        stacked = np.stack([stay, prev1, prev2, entry_s, word_skip, prev4])
        choice = np.argmax(stacked, axis=0)
        new_score = stacked[choice, np.arange(S)] + emit
        bp[t] = choice
        entry_src[t] = src

        # gaps: stay, or come from the end of the line before them
        gap_from_line = np.concatenate(([NEG], end_scores))
        g_choice = gap_from_line > gap
        new_gap = np.where(g_choice, gap_from_line, gap) + lp[t, blank_id] + GAP_BLANK_BONUS
        gap_bp[t] = np.where(g_choice, np.arange(L + 1) - 1, -1)

        score, gap = new_score, new_gap

    # backtrack from the best end state (line end or gap)
    end_scores = np.maximum(score[ends], score[ends - 1])
    path = np.zeros(T, dtype=np.int64)
    if gap.max() >= end_scores.max():
        cur = -1 - int(np.argmax(gap))
    else:
        li = int(np.argmax(end_scores))
        cur = int(ends[li] if score[ends[li]] >= score[ends[li] - 1] else ends[li] - 1)
    for t in range(T - 1, -1, -1):
        path[t] = cur
        if t == 0:
            break
        if cur < 0:  # in a gap
            g = -1 - cur
            src_line = gap_bp[t, g]
            if src_line >= 0:
                e = ends[src_line]
                # the end state that was best at t-1 is unknown here; re-derive from scores is
                # not stored, so prefer the final blank (both are "end of line")
                cur = int(e)
        else:
            c = bp[t, cur]
            if c == 1:
                cur -= 1
            elif c == 2:
                cur -= 2
            elif c == 4:
                cur = int(lay.word_skip_src[cur])
            elif c == 5:
                cur -= 4
            elif c == 3:
                li = lay.line_of[cur]
                src = entry_src[t, li]
                if src < 0:
                    cur = src  # came from gap (-1 - g)
                else:
                    cur = int(ends[src])
    frame_lp = np.where(path >= 0, lp[np.arange(T), lay.tokens[np.maximum(path, 0)]], lp[:, blank_id])
    return path, frame_lp


def _lines_from_path(
    path: np.ndarray, frame_lp: np.ndarray, lay: _Layout, sheet: list[SheetLine],
    kept_words: list[list[str]], frame_sec: float, offset: float,
) -> list[SongLine]:
    out: list[SongLine] = []
    T = len(path)
    t = 0
    while t < T:
        s = path[t]
        if s < 0:
            t += 1
            continue
        li = int(lay.line_of[s])
        t0 = t
        # a line occurrence: consecutive frames in this line's states, moving forward
        # (a word skip moves forward by several states in one frame)
        while t + 1 < T and path[t + 1] >= 0 and lay.line_of[path[t + 1]] == li and path[t + 1] >= path[t]:
            t += 1
        seg = path[t0 : t + 1]
        lps = frame_lp[t0 : t + 1]
        word_frames: dict[int, list[int]] = {}
        char_lp = []
        chars_visited: set[int] = set()
        prev_state = -1
        for k, st in enumerate(seg):
            if not lay.is_blank[st]:
                word_frames.setdefault(int(lay.word_of[st]), []).append(t0 + k)
                chars_visited.add(int(st))
                if st != prev_state:
                    char_lp.append(lps[k])
            prev_state = st
        n_line_chars = int(np.sum(~lay.is_blank[lay.line_first[li] : lay.line_last[li] + 1]))
        words = kept_words[li]
        if word_frames and char_lp:
            heard = {w: (offset + fr[0] * frame_sec, offset + (fr[-1] + 1) * frame_sec) for w, fr in word_frames.items()}
            song_words = _fill_skipped(words, heard)
            n_chars = sum(len(romanize(w)) for w in words)
            enough = (len(heard) >= max(1, MIN_WORDS_HEARD * len(words)) and (len(words) < 2 or len(heard) >= 2)
                      and len(chars_visited) >= MIN_CHARS_HEARD * n_line_chars)
            span = song_words[-1].end - song_words[0].start
            conf = float(np.mean(char_lp))
            if enough and span <= MAX_SEC_PER_CHAR * max(n_chars, 1) and conf >= MIN_LINE_CONFIDENCE:
                out.append(SongLine(
                    index=sheet[li].index, text=sheet[li].text, section=sheet[li].section, repeats=sheet[li].repeats,
                    start=song_words[0].start, end=song_words[-1].end, confidence=round(conf, 3),
                    words=song_words,
                ))
        t += 1
    return out


def _fill_skipped(words: list[str], heard: dict[int, tuple[float, float]]) -> list[SongWord]:
    """Times for every word of a line: aligned words keep theirs, skipped ones are spread over
    the gap between their aligned neighbours (by length), or just before/after the line."""
    per_char = float(np.median([(e - s) / max(1, len(romanize(words[w]))) for w, (s, e) in heard.items()]))
    times: list[tuple[float, float] | None] = [heard.get(i) for i in range(len(words))]
    i = 0
    while i < len(words):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(words) and times[j] is None:
            j += 1
        run = words[i:j]
        lens = [max(1, len(romanize(w))) for w in run]
        if i > 0 and j < len(words):
            a, b = times[i - 1][1], times[j][0]
        elif i == 0:
            b = times[j][0]
            a = b - per_char * sum(lens)
        else:
            a = times[i - 1][1]
            b = a + per_char * sum(lens)
        b = max(b, a + 0.05 * len(run))
        cursor = a
        for k, n in enumerate(lens):
            dur = (b - a) * n / sum(lens)
            times[i + k] = (cursor, cursor + dur)
            cursor += dur
        i = j
    return [SongWord(w, round(max(0.0, s), 3), round(max(0.0, e), 3)) for w, (s, e) in zip(words, times)]


def align_lines(audio: np.ndarray, lyrics_text: str, offset: float = 0.0,
                vocals: np.ndarray | None = None) -> list[SongLine]:
    """Align the lyric sheet to 16 kHz mono audio. `offset` is added to every time.
    `vocals` (separated vocal track, 16 kHz) is aligned instead of the mix when given."""
    sheet = parse_sheet(lyrics_text)
    if not sheet or len(audio) < SAMPLE_RATE:
        return []
    lp, vocab, blank_id, frame_sec = emissions(vocals if vocals is not None else audio)
    lay, kept = _layout(sheet, vocab, blank_id)
    path, frame_lp = _viterbi(lp, lay, blank_id)
    return _lines_from_path(path, frame_lp, lay, sheet, kept, frame_sec, offset)


# --- vocal separation -----------------------------------------------------------------

_DEMUCS = None


def separate_vocals(wav_path: str, cache_path: Path | None = None) -> np.ndarray | None:
    """Isolated vocals (16 kHz mono) via Demucs htdemucs, or None if unavailable.

    The band and crowd mask sung vocals; the aligner hears far more of the lyrics on the
    separated vocal track (on the sample: choruses and pre-chorus only appear after this).
    ~15 s for a 3-minute song on Apple silicon (MPS)."""
    if cache_path and cache_path.is_file():
        try:
            return np.load(cache_path)
        except (OSError, ValueError):
            pass
    global _DEMUCS
    try:
        import librosa
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        if _DEMUCS is None:
            _DEMUCS = get_model("htdemucs").eval()
        model = _DEMUCS
        from services import audio_io

        y, _ = audio_io.load(wav_path, sr=model.samplerate, mono=False)
        y = np.atleast_2d(y)
        if y.shape[0] == 1:
            y = np.vstack([y, y])
        wav = torch.from_numpy(y[:2].astype(np.float32))
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        device = torch_device()  # cuda > mps > cpu
        try:
            with torch.inference_mode():
                out = apply_model(model, ((wav - mean) / std)[None], device=device, split=True,
                                  overlap=0.25, progress=False)[0]
        except Exception as exc:  # noqa: BLE001 - GPU out of memory / missing CUDA libs: CPU
            if device == "cpu" or not is_device_failure(exc):
                raise
            log.warning("Demucs failed on %s (%s); separating on the CPU", device, exc)
            if device == "cuda":
                torch.cuda.empty_cache()
            with torch.inference_mode():
                out = apply_model(model.cpu(), ((wav - mean) / std)[None], device="cpu", split=True,
                                  overlap=0.25, progress=False)[0]
        vocals = (out[model.sources.index("vocals")] * std + mean).mean(0).cpu().numpy()
        vocals16 = librosa.resample(vocals, orig_sr=model.samplerate, target_sr=SAMPLE_RATE).astype(np.float32)
    except Exception as exc:  # noqa: BLE001 - separation is an enhancement, never a requirement
        log.warning("Vocal separation unavailable (%s); aligning on the full mix", exc)
        return None
    if cache_path:
        np.save(cache_path, vocals16)
    return vocals16


# --- energy, beats, whole map ---------------------------------------------------------


def _energy_curve(audio: np.ndarray, sr: int, step: float) -> list[float]:
    hop = int(step * sr)
    if hop <= 0 or len(audio) < hop:
        return []
    frames = len(audio) // hop
    rms = np.sqrt(np.mean(audio[: frames * hop].reshape(frames, hop) ** 2, axis=1))
    hi = np.percentile(rms, 95) or 1.0
    return [round(float(min(1.0, v / hi)), 3) for v in rms]


def build_song_map(wav_path: str, lyrics_text: str, beats: list[float], job_dir: str | None = None) -> SongMap:
    """Align the full lyric sheet over the whole song (cached in {job_dir}/song_map.json)."""
    cache = Path(job_dir) / "song_map.json" if job_dir else None
    if cache and cache.is_file():
        try:
            song = SongMap.from_json(cache.read_text(encoding="utf-8"))
            # the sections / hooks come from the sheet, so maps cached by an older heuristic
            # (e.g. before ad-libs were ignored) get the current ones
            sheet = {ln.index: ln for ln in parse_sheet(lyrics_text)}
            for line in song.lines:
                if line.index in sheet and sheet[line.index].text == line.text:
                    line.repeats = sheet[line.index].repeats
                    line.section = sheet[line.index].section
            return song
        except (ValueError, TypeError, KeyError):
            pass
    from services import audio_io

    audio, _ = audio_io.load(wav_path, sr=SAMPLE_RATE, mono=True)
    vocals = separate_vocals(wav_path, Path(job_dir) / "vocals_16k.npy" if job_dir else None)
    lines = align_lines(audio, lyrics_text, vocals=vocals)
    song = SongMap(
        duration=round(len(audio) / SAMPLE_RATE, 3),
        lines=lines,
        beats=beats,
        energy=_energy_curve(audio, SAMPLE_RATE, 0.5),
    )
    if cache:
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(song.to_json(), encoding="utf-8")
        tmp.replace(cache)
    return song
