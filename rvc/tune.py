"""Gentle pitch correction for a person's own dry singing.

The voice must stay theirs, so nothing is re-synthesised by a model: the recording's own
glottal periods are moved closer together or further apart (TD-PSOLA). Formants -- what makes a
voice recognisable -- are not touched, and unvoiced sounds are copied sample for sample.

What is corrected is each NOTE's centre, by one steady amount per note. The movement inside a
note (vibrato, gamak) and the slides between notes (meend) are carried over as sung. Notes are
pulled to the scale the person is actually singing -- the semitones they spend time on, relative
to their own Sa -- not to a western major/minor template, which would "correct" a raga's komal
and tivra swars into wrong ones. A slow drift away from the starting pitch, which everybody has
when singing without music, is followed while deciding which note was meant and then removed.

numpy only, no GPU: the caller supplies f0 (Hz per 10 ms, 0 = unvoiced).
"""
from __future__ import annotations


import numpy as np

HOP_S = 0.01
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# strength = share of a note's error removed; flatten = share of the slow wander inside a held
# note removed (vibrato is faster than the smoothing window, so it always survives).
LEVELS = {"off": (0.0, 0.0), "light": (0.6, 0.0), "natural": (0.9, 0.25), "strong": (1.0, 0.7)}


def midi(f0: np.ndarray) -> np.ndarray:
    out = np.full(len(f0), np.nan)
    v = f0 > 0
    out[v] = 69 + 12 * np.log2(f0[v] / 440.0)
    return out


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n < 2 or len(x) < 2:
        return x
    n = min(n, len(x)) | 1
    pad = np.pad(x, n // 2, mode="edge")
    w = np.hanning(n + 2)[1:-1]
    return np.convolve(pad, w / w.sum(), mode="valid")[:len(x)]


def voiced_runs(m: np.ndarray, min_frames: int = 6) -> list[tuple[int, int]]:
    runs, i, n = [], 0, len(m)
    while i < n:
        if np.isnan(m[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and not np.isnan(m[j + 1]) and abs(m[j + 1] - m[j]) < 5:
            j += 1
        if j - i + 1 >= min_frames:
            runs.append((i, j + 1))
        i = j + 1
    return runs


def notes(m: np.ndarray) -> list[dict]:
    """Held notes: where the vibrato-smoothed pitch stays within a semitone band >= 90 ms."""
    out = []
    for a, b in voiced_runs(m):
        s = _smooth(m[a:b], 17)
        i = 0
        while i < len(s):
            j, centre = i, s[i]
            while j + 1 < len(s) and abs(s[j + 1] - centre) < 0.55:
                j += 1
                centre += (s[j] - centre) / min(j - i + 1, 25)
            if j - i + 1 >= 9:
                k = max(1, (j - i + 1) // 6)          # ignore the slide in and out
                out.append({"a": a + i, "b": a + j + 1,
                            "c": float(np.median(m[a + i + k:a + j + 1 - k]))})
            i = j + 1
    return out


# Krumhansl-Kessler key profiles
_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_of(hist: np.ndarray) -> tuple[int, str]:
    best = max(((float(np.corrcoef(np.roll(p, k), hist)[0, 1]), k, name)
                for p, name in ((_MAJ, "major"), (_MIN, "minor")) for k in range(12)))
    return best[1], best[2]


def plan(f0: np.ndarray, level: str = "natural") -> dict:
    """The correction in semitones per frame, plus what was heard."""
    strength, flatten = LEVELS[level]
    m = midi(f0)
    ns = notes(m)
    if len(ns) < 3:
        return {"shift": np.zeros(len(f0)), "notes": len(ns), "key": None, "error_cents": None, "unsure": None, "scale": [],
                "tuning_cents": 0.0}
    c = np.array([n["c"] for n in ns])
    at = np.array([(n["a"] + n["b"]) / 2 for n in ns]) * HOP_S
    dur = np.array([n["b"] - n["a"] for n in ns], float)
    # Long notes say where the singer's pitch really sits; passing notes hardly count.
    w = np.minimum(dur, 120) ** 1.5
    # The singer's own reference (how far from concert pitch), followed through the song: the
    # local average around each note, held to the whole song's average when notes are few.
    z = np.exp(2j * np.pi * c)
    whole = np.sum(w * z) / w.sum()
    local = np.array([np.sum(w * np.exp(-0.5 * ((at - t) / 8.0) ** 2) * z) for t in at])
    refs = np.unwrap(np.angle(local + 0.15 * w.sum() * whole)) / (2 * np.pi)
    refs -= round(float(np.average(refs, weights=w)))
    rel = c - refs
    # The scale is the semitones really held. One that hardly is, or that sits beside a much
    # stronger one, is a mis-hit of that neighbour.
    hist = np.zeros(12)
    for d, wt in zip(np.round(rel), w):
        hist[int(d) % 12] += wt
    share = hist / hist.sum()
    allowed = [k for k in range(12) if share[k] >= 0.02
               and share[k] > 0.12 * max(share[k - 1], share[(k + 1) % 12])]
    target = np.empty(len(c))
    for i, x in enumerate(rel):
        cand = [d for d in range(int(x) - 3, int(x) + 5) if d % 12 in allowed] or [round(x)]
        target[i] = min(cand, key=lambda d: abs(d - x))
        if abs(target[i] - x) > 0.75:                  # a real passing note, not a missed one
            target[i] = round(x)
    dev = target - rel                                 # the singer's error, tuning apart
    # A very short note is an ornament with no settled centre: correct it less.
    sure = np.clip(dur / 14.0, 0.4, 1.0)
    tonic, mode = key_of(hist)

    shift = np.full(len(f0), np.nan)
    for n, d, r, q in zip(ns, dev, refs, sure):
        a, b = n["a"], n["b"]
        # Matching the band's concert pitch (-r) moves everything alike and is always done.
        s = np.full(b - a, -r + strength * q * d)
        if flatten and b - a >= 30:
            slow = _smooth(m[a:b], 31) - n["c"]       # ~0.3 s: slower than any vibrato
            s -= flatten * np.clip(slow, -0.5, 0.5) * np.hanning(b - a) ** 0.25
        shift[a:b] = s
    idx = np.arange(len(f0))
    have = ~np.isnan(shift)
    shift = np.interp(idx, idx[have], shift[have])     # slides glide between their notes
    shift = _smooth(shift, 9 if level != "strong" else 5)
    return {"shift": shift, "notes": len(ns), "key": f"{NOTES[tonic]} {mode}",
            "scale": [NOTES[k] for k in allowed],
            "error_cents": round(100 * float(np.average(np.abs(dev), weights=w)), 1),
            "unsure": round(float(w[np.abs(dev) > 0.38].sum() / w.sum()), 2),
            "tuning_cents": round(100 * float(np.average(refs, weights=w)), 1)}


def _marks(y: np.ndarray, sr: int, f: np.ndarray, s0: int, s1: int) -> np.ndarray:
    """One mark per glottal period in y[s0:s1], each matched to the previous by correlation."""
    T = sr / f[s0]
    first = s0 + int(np.argmax(np.abs(y[s0:min(s1, s0 + int(1.2 * T))])))
    marks, t = [first], first
    while True:
        T = sr / f[min(t, s1 - 1)]
        h = int(T / 2)
        lo, hi = t + int(0.82 * T), t + int(1.18 * T)
        if hi + h >= min(s1 + h, len(y)) or t - h < 0:
            if t - h < 0 and hi + h < len(y) and t + int(T) < s1:
                t += int(round(T))
                marks.append(t)
                continue
            break
        tpl = y[t - h:t + h]
        seg = y[lo - h:hi + h]
        corr = np.correlate(seg, tpl, mode="valid")
        e = np.cumsum(np.concatenate([[0.0], seg ** 2]))
        norm = np.sqrt(e[2 * h:] - e[:-2 * h][:len(e) - 2 * h] + 1e-9)[:len(corr)]
        t = lo + int(np.argmax(corr[:len(norm)] / norm))
        if t >= s1:
            break
        marks.append(t)
    return np.array(marks)


def psola(y: np.ndarray, sr: int, f0: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Shift the pitch of mono y by `shift` semitones (per 10 ms frame), formants kept."""
    y = y.astype(np.float64)
    out = y.copy()
    n = len(y)
    m = midi(f0)
    fade = int(0.006 * sr)
    tt = np.arange(len(f0)) * HOP_S * sr
    for a, b in voiced_runs(m, 4):
        if np.max(np.abs(shift[a:b])) < 0.02:
            continue
        s0, s1 = int(a * HOP_S * sr), min(int(b * HOP_S * sr), n)
        if s1 - s0 < 4 * fade:
            continue
        f = np.interp(np.arange(n if s1 >= n else s1 + 1)[s0:], tt[a:b], f0[a:b])
        full = np.zeros(s1 + 1)
        full[s0:s0 + len(f)] = f[:s1 + 1 - s0]
        full[full == 0] = f0[a]
        marks = _marks(y, sr, full, s0, s1)
        if len(marks) < 4:
            continue
        acc, win = np.zeros(s1 - s0), np.zeros(s1 - s0)
        ratio = 2 ** (np.interp(marks, tt, shift) / 12)
        gaps = np.diff(marks)
        gaps = np.append(gaps, gaps[-1])
        t, end = float(marks[0]), marks[-1]
        while t <= end:
            i = int(np.searchsorted(marks, t))
            if i > 0 and (i == len(marks) or t - marks[i - 1] < marks[i] - t):
                i -= 1
            c, T = int(marks[i]), int(gaps[i])
            lo = min(T, c)
            hi = min(T, n - c)
            g = y[c - lo:c + hi]
            wd = 0.5 * (1 + np.cos(np.pi * np.arange(-lo, hi) / T))
            p = int(round(t)) - lo - s0
            q0, q1 = max(0, p), min(s1 - s0, p + len(g))
            if q1 > q0:
                acc[q0:q1] += (g * wd)[q0 - p:q1 - p]
                win[q0:q1] += wd[q0 - p:q1 - p]
            t += T / ratio[i]
        good = win > 0.2
        seg = y[s0:s1].copy()
        seg[good] = acc[good] / np.maximum(win[good], 0.5)
        x = np.zeros(s1 - s0)
        g0, g1 = max(0, int(marks[0]) - s0), min(s1 - s0, int(marks[-1]) - s0)
        if g1 - g0 < 3 * fade:
            continue
        x[g0:g1] = 1
        r = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        x[g0:g0 + fade] = r
        x[g1 - fade:g1] = r[::-1]
        out[s0:s1] = x * seg + (1 - x) * y[s0:s1]
    return out.astype(np.float32)


def tempo_of(y22: np.ndarray, sr: int = 22050) -> tuple[float | None, float]:
    """(bpm, how steady 0..1) of a voice alone; low steadiness means free time (alaap)."""
    import librosa
    on = librosa.onset.onset_strength(y=y22, sr=sr, hop_length=512)
    if len(on) < 200:
        return None, 0.0
    ac = librosa.autocorrelate(on - on.mean(), max_size=int(3 * sr / 512))
    ac = ac / (ac[0] + 1e-9)
    lags = np.arange(1, len(ac))
    bpm = 60 * sr / 512 / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 95) / 0.7) ** 2)
    ok = (bpm >= 55) & (bpm <= 180)
    k = int(np.argmax(np.where(ok, ac[1:] * prior, -1)))
    return round(float(bpm[k]), 1), round(float(max(0.0, ac[k + 1])), 3)
