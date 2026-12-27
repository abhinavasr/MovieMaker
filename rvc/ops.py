"""GPU operations for the studio's voice service, one per process.

`server.py` runs each of these as `python ops.py <op> <args.json> <result.json>` so the
CUDA context, the separator and the RVC model are all freed when it exits — the card is
shared with WIS, songs and speech, and nothing may stay resident between jobs. The RVC
trainer also ends with os._exit(0), so it has to live in a child process anyway.

Everything is Ultimate RVC 0.6's own core API; see docs/VOICE_API_SPEC.md §10.
"""
from __future__ import annotations

import glob
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path(os.getenv("RVC_DATA", "/data"))
DATASETS = DATA / "datasets"          # cleaned clips, per voice
WORK = DATA / "work"                  # per-job scratch, deleted after the job


# --------------------------------------------------------------------------- analysis

_rmvpe = None


def _pitch(wav16: np.ndarray) -> np.ndarray:
    """RMVPE f0 in Hz per 10 ms frame (0 = unvoiced). Accurate on singing."""
    global _rmvpe
    if _rmvpe is None:
        import torch
        from ultimate_rvc.common import RVC_MODELS_DIR
        from ultimate_rvc.rvc.lib.predictors.RMVPE import RMVPE0Predictor
        _rmvpe = RMVPE0Predictor(str(RVC_MODELS_DIR / "predictors" / "rmvpe.pt"),
                                 device="cuda" if torch.cuda.is_available() else "cpu")
    out = []
    step = 16000 * 30                  # 30 s windows keep memory flat on long clips
    for i in range(0, len(wav16), step):
        out.append(_rmvpe.infer_from_audio(wav16[i:i + step], thred=0.03))
    return np.concatenate(out) if out else np.zeros(0)


def _load16(path) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(path), sr=16000, mono=True)
    return y.astype(np.float32)


def _plateaus(f0: np.ndarray, min_frames=20, max_cents=60.0):
    """Runs of voiced frames that hold one pitch (a sung note): (start, end) indices."""
    runs, i, n = [], 0, len(f0)
    while i < n:
        if f0[i] <= 0:
            i += 1
            continue
        j, ref = i, f0[i]
        while j + 1 < n and f0[j + 1] > 0 and abs(1200 * math.log2(f0[j + 1] / ref)) < max_cents:
            j += 1
            ref = 0.9 * ref + 0.1 * f0[j]
        if j - i + 1 >= min_frames:
            runs.append((i, j + 1))
        i = j + 1
    return runs


def analyse(wav16: np.ndarray) -> dict:
    """What a clip contains: how much is sung vs spoken, and the pitch it lives at."""
    import librosa
    f0 = _pitch(wav16)
    voiced = f0 > 0
    frame_s = 0.01
    held = _plateaus(f0)
    held_s = sum(e - s for s, e in held) * frame_s
    voiced_s = float(voiced.sum()) * frame_s
    # Sung audio spends most voiced time on held notes; speech glides between pitches.
    singing_ratio = held_s / voiced_s if voiced_s else 0.0
    rms = librosa.feature.rms(y=wav16, frame_length=1024, hop_length=160)[0]
    db = 20 * np.log10(rms + 1e-9)
    loud = db > (db.max() - 40)
    out = {"duration_s": round(len(wav16) / 16000, 2), "voiced_s": round(voiced_s, 2),
           "held_s": round(held_s, 2), "singing_ratio": round(singing_ratio, 3),
           "noise_db": round(float(np.percentile(db, 10)), 1),
           "clipping": bool(np.mean(np.abs(wav16) > 0.99) > 1e-4),
           "usable_s": round(float(loud.sum()) * 0.01, 2)}
    if voiced.sum() > 50:
        v = f0[voiced]
        out["f0"] = {f"p{p}": round(float(np.percentile(v, p)), 1) for p in (5, 25, 50, 75, 95)}
    return out


NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note(hz: float) -> str:
    m = int(round(69 + 12 * math.log2(hz / 440.0)))
    return f"{NOTES[m % 12]}{m // 12 - 1}"


def voice_type(mid_hz: float) -> str:
    # By the median SUNG pitch (singers sit mid-range): bass < C#3, baritone < F3,
    # tenor < A#3, alto < D4, mezzo < F#4, soprano above.
    for name, top in (("bass", 140), ("baritone", 175), ("tenor", 230), ("alto", 295),
                      ("mezzo", 370)):
        if mid_hz < top:
            return name
    return "soprano"


def profile(paths: list[str]) -> dict:
    """Layer 2: range, vibrato and tone from the person's cleaned singing."""
    import librosa
    f0s, vib_rate, vib_ext, long_notes, with_vib, flat, cent, dyn = [], [], [], 0, 0, [], [], []
    best = (0.0, None)
    for p in paths:
        y = _load16(p)
        f0 = _pitch(y)
        f0s.append(f0[f0 > 0])
        for s, e in _plateaus(f0, min_frames=40, max_cents=120):
            seg = f0[s:e]
            cents = 1200 * np.log2(seg / np.median(seg))
            cents = cents - np.convolve(cents, np.ones(25) / 25, mode="same")   # drop the glide
            power = np.abs(np.fft.rfft(cents * np.hanning(len(cents)))) ** 2
            freqs = np.fft.rfftfreq(len(cents), 0.01)
            band = (freqs >= 4) & (freqs <= 8)
            share = power[band].sum() / (power[(freqs >= 0.5) & (freqs <= 15)].sum() + 1e-9)
            extent = math.sqrt(2) * float(np.std(cents))     # +/- cents of a sine wobble
            long_notes += 1
            # A vibrato note: most of the wobble sits at 4-8 Hz and it is audible (> 10 c).
            if band.any() and share > 0.5 and extent > 10:
                with_vib += 1
                vib_rate.append(float(freqs[band][power[band].argmax()]))
                vib_ext.append(extent)
        sf = librosa.feature.spectral_flatness(y=y, hop_length=160)[0]
        sc = librosa.feature.spectral_centroid(y=y, sr=16000, hop_length=160)[0]
        n = min(len(sf), len(f0))
        vmask = f0[:n] > 0
        if vmask.any():
            flat.append(float(np.median(sf[:n][vmask])))
            cent.append(float(np.median(sc[:n][vmask])))
        rms = librosa.feature.rms(y=y, hop_length=160)[0][:n]
        if vmask.any():
            d = 20 * np.log10(rms[vmask] + 1e-9)
            dyn.append(float(np.percentile(d, 90) - np.percentile(d, 10)))
        held = sum(e - s for s, e in _plateaus(f0)) * 0.01
        if held > best[0]:
            best = (held, p)
    allf = np.concatenate(f0s) if f0s else np.zeros(0)
    if len(allf) < 100:
        raise RuntimeError("no singing pitch found in the clips")
    pct = {p: float(np.percentile(allf, p)) for p in (5, 25, 50, 75, 95)}
    # Heuristic scales (not calibrated against labelled voices): spectral flatness of
    # voiced frames spans decades, so it is mapped on a log scale.
    breath = float(np.clip((math.log10(np.median(flat)) + 3.0) / 1.5, 0, 1)) if flat else None
    bright = float(np.clip((np.median(cent) - 900) / 1800, 0, 1)) if cent else None
    vib = {"rate_hz": round(float(np.median(vib_rate)), 2) if vib_rate else None,
           "extent_cents": round(float(np.median(vib_ext)), 1) if vib_ext else None,
           "share_of_long_notes": round(with_vib / long_notes, 2) if long_notes else 0.0}
    vt = voice_type(pct[50])
    words = [("breathy" if breath and breath > 0.55 else "clear" if breath is not None and breath < 0.3
              else "soft"), ("bright" if bright and bright > 0.6 else "warm" if bright is not None
                             and bright < 0.4 else ""), vt]
    cap = " ".join(w for w in words if w) + " voice"
    if vib["share_of_long_notes"] >= 0.4 and vib["rate_hz"]:
        speed = "quick" if vib["rate_hz"] >= 6 else "slow" if vib["rate_hz"] < 5 else "gentle"
        depth = "wide" if (vib["extent_cents"] or 0) > 60 else "light"
        cap += f", {depth} {speed} vibrato on held notes"
    elif long_notes:
        cap += ", straight tone with little vibrato"
    d = float(np.median(dyn)) if dyn else None
    if d is not None:
        cap += ", wide dynamics" if d > 18 else ", even dynamics" if d < 10 else ""
    return {"range": {"low_hz": round(pct[5], 1), "low_note": note(pct[5]),
                      "mid_hz": round(pct[50], 1), "mid_note": note(pct[50]),
                      "high_hz": round(pct[95], 1), "high_note": note(pct[95]),
                      "comfortable": [note(pct[25]), note(pct[75])]},
            "voice_type": vt, "vibrato": vib,
            "tone": {"breathiness": round(breath, 2) if breath is not None else None,
                     "brightness": round(bright, 2) if bright is not None else None,
                     "dynamics_db": round(d, 1) if d is not None else None},
            "style_caption": cap, "reference_clip": Path(best[1]).stem if best[1] else None}


# --------------------------------------------------------------------------- operations

def _sep(src, work, model, seg):
    from ultimate_rvc.core.generate.song_cover import separate_audio
    return separate_audio(src, work, model, seg)


def _level(path) -> None:
    """Bring a quiet recording up to a normal level, in place. 2026-12-26: on a phone recording
    peaking around -15 dB the separator did not separate at all -- both outputs were the same
    sound, the "vocal" just 12 dB down -- and at a normal level it worked (vocal -20, noise -37)."""
    import soundfile as sf
    y, sr = sf.read(str(path), always_2d=True)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if 0.001 < peak < 0.7:
        sf.write(str(path), y * (0.89 / peak), sr, subtype="FLOAT")


def op_clean(a: dict) -> dict:
    """One uploaded clip -> dry lead vocal in the voice's dataset, plus its analysis."""
    from ultimate_rvc.typing_extra import SegmentSize, SeparationModel
    work = WORK / a["job"]
    work.mkdir(parents=True, exist_ok=True)
    try:
        src = work / "in.wav"
        _ffmpeg(a["src"], src, sr=44100)
        _level(src)
        raw = analyse(_load16(src))
        vocals, music = _sep(src, work, SeparationModel.UVR_MDX_NET_VOC_FT, SegmentSize.SEG_512)
        _reverb, dry = _sep(vocals, work, SeparationModel.REVERB_HQ_BY_FOXJOY, SegmentSize.SEG_256)
        y = _load16(dry)
        m = _load16(music)
        v_rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
        m_rms = float(np.sqrt(np.mean(m ** 2)) + 1e-9)
        out = DATASETS / a["voice"]
        out.mkdir(parents=True, exist_ok=True)
        dest = out / f"{a['clip']}.wav"
        _trim_silence(dry, dest)
        res = analyse(_load16(dest))
        res["music_removed"] = bool(20 * math.log10(m_rms / v_rms) > -20)
        res["original_s"] = raw["duration_s"]
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _ffmpeg(src, dst, sr=None, extra=()):
    import subprocess
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "2"]
    if sr:
        cmd += ["-ar", str(sr)]
    subprocess.run(cmd + list(extra) + [str(dst)], check=True)


def _trim_silence(src, dst):
    """Drop stretches quieter than -45 dB below the peak (kept gaps <= 0.4 s)."""
    import soundfile as sf
    y, sr = sf.read(str(src), always_2d=True)
    mono = y.mean(axis=1)
    hop = int(sr * 0.02)
    frames = len(mono) // hop
    if frames == 0:
        sf.write(str(dst), y, sr)
        return
    e = np.sqrt(np.mean(mono[:frames * hop].reshape(frames, hop) ** 2, axis=1))
    db = 20 * np.log10(e + 1e-9)
    keep = db > db.max() - 45
    # keep short gaps so phrases are not glued together
    k = keep.copy()
    gap = 0
    for i in range(frames):
        if keep[i]:
            if 0 < gap <= 20:
                k[i - gap:i] = True
            gap = 0
        else:
            gap += 1
    idx = np.repeat(k, hop)
    sf.write(str(dst), y[:frames * hop][idx], sr)


def op_prepare(a: dict) -> dict:
    """Preprocess the voice's cleaned clips and extract pitch/content features (GPU)."""
    from ultimate_rvc.core.train.extract import extract_features
    from ultimate_rvc.core.train.prepare import preprocess_dataset
    from ultimate_rvc.typing_extra import (AudioSplitMethod, EmbedderModel, F0Method,
                                           TrainingSampleRate)
    ds = DATASETS / a["voice"]
    files = sorted(glob.glob(str(ds / "*.wav")))
    if not files:
        raise RuntimeError("the voice has no clips")
    t0 = time.time()
    preprocess_dataset(a["voice"], ds, sample_rate=TrainingSampleRate.HZ_40K,
                       filter_audio=True, split_method=AudioSplitMethod.AUTOMATIC,
                       chunk_len=3.0, overlap_len=0.3, cpu_cores=min(8, os.cpu_count() or 4))
    extract_features(a["voice"], f0_method=F0Method.RMVPE, embedder_model=EmbedderModel.CONTENTVEC,
                     include_mutes=2, cpu_cores=min(8, os.cpu_count() or 4))
    return {"seconds": round(time.time() - t0, 1), "clips": len(files)}


def _training_dir(voice: str) -> Path:
    from ultimate_rvc.common import TRAINING_MODELS_DIR
    return TRAINING_MODELS_DIR / voice


def epochs_saved(voice: str) -> int:
    """The epoch the resumable checkpoint holds (0 = none yet)."""
    g = _training_dir(voice) / "G_2333333.pth"
    if not g.exists():
        return 0
    import torch
    return int(torch.load(str(g), map_location="cpu", weights_only=False).get("iteration", 0))


# The trainer saves when the ABSOLUTE epoch is a multiple of save_interval (not at the
# end of a run), so every slice must end on a multiple of this grain or its tail is lost.
GRAIN = 10


def op_train_slice(a: dict) -> dict:
    """Train from the last checkpoint up to `until` epochs (rounded up to GRAIN)."""
    from ultimate_rvc.core.train.train import run_training
    from ultimate_rvc.typing_extra import PrecisionType, Vocoder
    start = epochs_saved(a["voice"])
    until = -(-int(a["until"]) // GRAIN) * GRAIN
    if until <= start:
        return {"epochs_done": start, "seconds": 0.0, "stopped_early": False,
                "best": (_training_dir(a["voice"]) / f"{a['voice']}_best.pth").exists()}
    t0 = time.time()
    run_training(a["voice"], num_epochs=until, batch_size=int(a.get("batch_size", 8)),
                 save_interval=GRAIN, detect_overtraining=bool(a.get("detect_overtraining", True)),
                 overtraining_threshold=int(a.get("overtraining_threshold", 50)),
                 vocoder=Vocoder.HIFI_GAN, precision=PrecisionType.BF16)
    done = epochs_saved(a["voice"])
    # Overtraining detection ends the run itself, before `until`.
    stopped_early = done < until
    return {"epochs_done": done, "seconds": round(time.time() - t0, 1),
            "stopped_early": stopped_early,
            "best": (_training_dir(a["voice"]) / f"{a['voice']}_best.pth").exists()}


def op_finalize(a: dict) -> dict:
    """Install the best weights + index as a usable voice; drop training leftovers; profile."""
    from ultimate_rvc.common import VOICE_MODELS_DIR
    td = _training_dir(a["voice"])
    best = td / f"{a['voice']}_best.pth"
    index = sorted(td.glob("*.index"))
    if not best.exists():
        raise RuntimeError("training produced no model")
    if not index:
        from ultimate_rvc.rvc.train.process.extract_index import main as make_index
        make_index(str(td), "Auto")
        index = sorted(td.glob("*.index"))
    dest = VOICE_MODELS_DIR / a["voice"]
    tmp = VOICE_MODELS_DIR / f".{a['voice']}.new"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy2(best, tmp / f"{a['voice']}.pth")
    if index:
        shutil.copy2(index[-1], tmp / f"{a['voice']}.index")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    prof = profile(sorted(glob.glob(str(DATASETS / a["voice"] / "*.wav"))))
    if a.get("drop_training", True):
        # The cleaned clips in DATASETS are kept (a retrain re-extracts from them);
        # everything derived here is regenerated on the next prepare.
        for pat in ("G_*.pth", "D_*.pth", "eval", "sliced_audios*", "f0*", "*extracted",
                    "*.index", f"{a['voice']}_best.pth", "added_*", "trained_*"):
            for p in td.glob(pat):
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    return {"profile": prof, "model_mb": round((dest / f"{a['voice']}.pth").stat().st_size / 1e6, 1)}


def _median_f0(path) -> float | None:
    f0 = _pitch(_load16(path))
    v = f0[f0 > 0]
    return float(np.median(v)) if len(v) > 50 else None


def _shift(a: dict, src_mid: float | None) -> tuple[int, int]:
    """(octaves, semitones). 'auto' moves only the vocal, by whole octaves, toward the
    voice's median, so the song stays in key with its music."""
    key = a.get("key", "auto")
    if key == "auto":
        if not src_mid or not a.get("target_mid_hz"):
            return 0, 0
        # Measured (synthetic singer, resemblyzer): a male lead converted at its own pitch
        # stayed closer to the ORIGINAL singer (0.84 vs 0.79); one octave up it became
        # closer to the trained voice (0.84 vs 0.78). Pitch range dominates who it
        # sounds like, so move by whole octaves once the gap is >= 5 semitones.
        semis = 12 * math.log2(float(a["target_mid_hz"]) / src_mid)
        octaves = 0 if abs(semis) < 5 else int(math.copysign(max(1, round(abs(semis) / 12)), semis))
        return octaves, 0
    k = int(key)
    if k % 12 == 0:
        return k // 12, 0
    return 0, k


def op_resing(a: dict) -> dict:
    """Separate a song, re-sing its lead vocal in the voice, mix back on the original music."""
    from ultimate_rvc.core.generate.common import convert
    from ultimate_rvc.core.generate.song_cover import mix_song, pitch_shift, postprocess
    from ultimate_rvc.typing_extra import (AudioExt, EmbedderModel, F0Method, RVCContentType,
                                           SegmentSize, SeparationModel)
    work = WORK / a["job"]
    work.mkdir(parents=True, exist_ok=True)
    out = Path(a["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    try:
        src = work / "song.wav"
        _ffmpeg(a["src"], src, sr=44100)
        _level(src)
        vocals, music = _sep(src, work, SeparationModel.UVR_MDX_NET_VOC_FT, SegmentSize.SEG_512)
        backing, lead = _sep(vocals, work, SeparationModel.UVR_MDX_NET_KARA_2, SegmentSize.SEG_512)
        _rev, dry = _sep(lead, work, SeparationModel.REVERB_HQ_BY_FOXJOY, SegmentSize.SEG_256)
        src_mid = _median_f0(dry)
        octaves, semis = _shift(a, src_mid)
        conv = convert(audio_track=dry, directory=work, model_name=a["voice"], n_octaves=octaves,
                       n_semitones=semis, f0_method=F0Method.RMVPE,
                       index_rate=float(a.get("index_rate", 0.75)), rms_mix_rate=0.25,
                       protect_rate=0.33, embedder_model=EmbedderModel.CONTENTVEC,
                       content_type=RVCContentType.VOCALS)
        rev = float(a.get("reverb", 0.2))
        wet = postprocess(conv, work, room_size=0.15 + 0.5 * rev, wet_level=rev,
                          dry_level=1.0 - 0.5 * rev, damping=0.7)
        m = pitch_shift(music, work, semis) if semis else music
        b = pitch_shift(backing, work, semis) if semis else backing
        tracks = [(wet, int(a.get("vocal_db", 0))), (m, int(a.get("music_db", 0)))]
        if a.get("keep_backing_vocals", True):
            tracks.append((b, int(a.get("backing_db", 0))))
        mixed = mix_song(tracks, work, 44100, AudioExt.MP3, "mix")
        shutil.copy2(mixed, out / "mix.mp3")
        for name, p in (("vocal", wet), ("music", m), ("backing", b)):
            _ffmpeg(p, out / f"{name}.mp3", extra=("-b:a", "192k"))
        return {"key_shift_semitones": 12 * octaves + semis, "source_mid_hz": src_mid}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def op_convert(a: dict) -> dict:
    """A dry vocal or speech clip -> the same performance in the voice (no separation)."""
    from ultimate_rvc.core.generate.common import convert
    from ultimate_rvc.typing_extra import EmbedderModel, F0Method, RVCContentType
    work = WORK / a["job"]
    work.mkdir(parents=True, exist_ok=True)
    out = Path(a["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    try:
        src = work / "in.wav"
        _ffmpeg(a["src"], src, sr=44100)
        octaves, semis = _shift(a, _median_f0(src) if a.get("key", "auto") == "auto" else None)
        speech = a.get("content") == "speech"
        conv = convert(audio_track=src, directory=work, model_name=a["voice"], n_octaves=octaves,
                       n_semitones=semis, f0_method=F0Method.RMVPE,
                       index_rate=float(a.get("index_rate", 0.75)),
                       rms_mix_rate=0.25 if not speech else 0.5, protect_rate=0.33,
                       embedder_model=EmbedderModel.CONTENTVEC,
                       content_type=RVCContentType.SPEECH if speech else RVCContentType.VOCALS)
        _ffmpeg(conv, out / "out.mp3", extra=("-b:a", "192k"))
        return {"key_shift_semitones": 12 * octaves + semis}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def op_separate(a: dict) -> dict:
    """A song -> lead vocal (dry), backing vocals, music. For the new-song pipeline."""
    from ultimate_rvc.typing_extra import SegmentSize, SeparationModel
    work = WORK / a["job"]
    work.mkdir(parents=True, exist_ok=True)
    out = Path(a["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    try:
        src = work / "song.wav"
        _ffmpeg(a["src"], src, sr=44100)
        _level(src)
        vocals, music = _sep(src, work, SeparationModel.UVR_MDX_NET_VOC_FT, SegmentSize.SEG_512)
        backing, lead = _sep(vocals, work, SeparationModel.UVR_MDX_NET_KARA_2, SegmentSize.SEG_512)
        for name, p in (("lead", lead), ("backing", backing), ("music", music)):
            _ffmpeg(p, out / f"{name}.wav")
        return {}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _rms(y, floor=-45.0) -> float:
    """RMS of the parts that sound (20 ms frames within `floor` dB of the loudest)."""
    y = np.asarray(y, dtype=np.float64)
    y = y if y.ndim == 1 else y.mean(axis=1)
    n = len(y) // 960
    if not n:
        return 1e-9
    e = np.mean(y[:n * 960].reshape(n, 960) ** 2, axis=1)
    keep = e > e.max() * 10 ** (floor / 10)
    return float(np.sqrt(e[keep].mean()) + 1e-9)


def op_tune(a: dict) -> dict:
    """A person's own singing -> the same take, cleaned and gently brought in tune (see tune.py).
    voice.wav: 48 kHz mono, silence around the singing trimmed. The timbre is never converted."""
    import librosa
    import soundfile as sf
    import tune
    from ultimate_rvc.typing_extra import SegmentSize, SeparationModel
    work = WORK / a["job"]
    work.mkdir(parents=True, exist_ok=True)
    out = Path(a["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    sr = 48000
    try:
        src = work / "in.wav"
        _ffmpeg(a["src"], src, sr=44100)
        _level(src)
        vocals, music = _sep(src, work, SeparationModel.UVR_MDX_NET_VOC_FT, SegmentSize.SEG_512)
        _reverb, dry = _sep(vocals, work, SeparationModel.REVERB_HQ_BY_FOXJOY, SegmentSize.SEG_256)
        mono = lambda p: librosa.load(str(p), sr=sr, mono=True)[0]          # noqa: E731
        voc, y, rest = mono(vocals), mono(dry), mono(music)
        if 20 * math.log10(_rms(voc) / _rms(rest)) < -15:
            raise RuntimeError("NOVOICE no clear singing voice was found in the recording")
        if 20 * math.log10(_rms(y) / _rms(voc)) < -6:      # the de-reverb took the voice with it
            y = voc
        # keep 0.15 s before the first sound and 0.6 s after the last
        n = len(y) // 480
        e = 10 * np.log10(np.mean(y[:n * 480].reshape(n, 480) ** 2, axis=1) + 1e-12)
        loud = np.where(e > np.percentile(e, 95) - 30)[0]
        i0, i1 = max(0, int(loud[0]) - 15) * 480, min(n, int(loud[-1]) + 60) * 480
        y = y[i0:i1]
        f0 = _pitch(librosa.resample(y, orig_sr=sr, target_sr=16000).astype(np.float32))
        p = tune.plan(f0, a.get("level", "natural"))
        if p["notes"] < 5:
            raise RuntimeError("NOVOICE there is too little singing in the recording to tune")
        z = tune.psola(y, sr, f0, p["shift"])
        z = z * (0.12 / _rms(z))                            # about -18 dB while singing
        peak = float(np.abs(z).max())
        if peak > 0.97:
            z = np.tanh(z / 0.97) * 0.97 if peak < 2 else z * (0.97 / peak)
        sf.write(str(out / "voice.wav"), z.astype(np.float32), sr)
        m = tune.midi(f0)
        on = p["shift"][:len(m)]
        held = [{"a": n["a"], "b": n["b"], "c": round(n["c"] + float(np.mean(on[n["a"]:n["b"]])), 2)}
                for n in tune.notes(m)]
        if p["key"] and held:
            p["key"] = _key_of(held)
        bpm, steady = tune.tempo_of(librosa.resample(z, orig_sr=sr, target_sr=22050))
        return {k: v for k, v in p.items() if k != "shift"} | {
            "duration_s": round(len(z) / sr, 2), "bpm": bpm, "steady": steady, "held": held,
            "had_music": bool(20 * math.log10(_rms(rest) / _rms(voc)) > -12),
            "music_db": round(20 * math.log10(_rms(rest) / _rms(voc)), 1)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# How well a chord tone sits with a sung note, by its distance in semitones above it.
_SITS = np.array([1, -1, -.1, .5, .5, .4, -.5, .8, .4, .5, -.1, -1.])


# Told apart from the instrument asked for, when judging which take sounds most like it.
_OTHERS = ["tabla", "dholak", "sitar", "bansuri bamboo flute", "harmonium", "violin", "sarangi",
           "shehnai", "santoor", "acoustic guitar", "electric guitar", "piano", "drum kit",
           "bass guitar", "synthesizer", "a person singing"]


def _hears(paths: list[str], name: str) -> list[dict]:
    """CLAP: how much each take sounds like `name`, and what it sounds most like. CPU."""
    import librosa
    import torch
    from transformers import ClapModel, ClapProcessor
    where = Path(os.getenv("URVC_MODELS_DIR", "/models")) / "clap"
    if not where.exists():
        return [{} for _ in paths]
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    model = ClapModel.from_pretrained(str(where)).eval()
    proc = ClapProcessor.from_pretrained(str(where))
    names = [name] + [o for o in _OTHERS if o != name]
    out = []
    for p in paths:
        y = librosa.load(p, sr=48000, mono=True)[0]
        y = y / (np.abs(y).max() + 1e-6) * 0.7
        # at most four 10 s windows spread over the take
        starts = np.unique(np.linspace(0, max(0, len(y) - 480000), 4).astype(int))
        with torch.no_grad():
            r = model(**proc(text=[f"the sound of {n}" for n in names],
                             audio=[y[i:i + 480000] for i in starts], sampling_rate=48000,
                             return_tensors="pt", padding=True))
            sim = (r.logits_per_audio / model.logit_scale_a.exp()).mean(0).numpy()
        out.append({"hears": round(float(sim[0]), 3), "rank": int((sim > sim[0]).sum()),
                    "like": names[int(sim.argmax())]})
    return out


def op_fit(a: dict) -> dict:
    """Score takes of one instrument layer against the sung notes (CPU). `fit` compares the take
    with itself moved to the 11 wrong keys: > 0 is in key; `level_db` finds silent takes."""
    import librosa
    out = []
    heard = _hears(a["takes"], a["hears"]) if a.get("hears") else [{} for _ in a["takes"]]
    for path, h in zip(a["takes"], heard):
        y = librosa.load(path, sr=22050, mono=True)[0]
        S = np.abs(librosa.stft(y, n_fft=4096, hop_length=1024))
        f = np.fft.rfftfreq(4096, 1 / 22050)
        ok = (f > 90) & (f < 2000)
        pc = np.round(69 + 12 * np.log2(f[ok] / 440)).astype(int) % 12
        C = np.stack([S[ok][pc == k].sum(0) for k in range(12)])
        C = C / (C.sum(0) + 1e-9)
        sc, W = np.zeros(12), 0.0
        lead = float(a.get("offset_s", 0))
        for n in a["held"]:
            i0 = int((n["a"] * 0.01 + lead) * 22050 / 1024)
            i1 = int((n["b"] * 0.01 + lead) * 22050 / 1024) + 1
            if i1 > C.shape[1]:
                continue
            c, w = C[:, i0:i1].mean(1), n["b"] - n["a"]
            W += w
            for j in range(12):
                sc[j] += w * float(np.dot(np.roll(_SITS, int(round(n["c"])) + j), c))
        sc /= max(W, 1.0)
        intro = y[:int(lead * 22050)]
        out.append({"fit": round(float((sc[0] - sc.mean()) / (sc.std() + 1e-9)), 2),
                    "level_db": round(20 * math.log10(_rms(y)), 1),
                    "intro_db": round(20 * math.log10(float(np.sqrt(np.mean(intro ** 2))) + 1e-9), 1)
                    if len(intro) else None, **h})
    return {"takes": out}


def _drone_note(held: list[dict]) -> int:
    """The Sa (pitch class) whose Sa + Pa drone sits best under the sung notes. The note the
    singing comes to rest on, and the long ones, are the best hints of it."""
    w = np.array([min(n["b"] - n["a"], 120) ** 1.5 for n in held])
    pc = np.array([int(round(n["c"])) % 12 for n in held])
    hist = np.bincount(pc, w, 12) / w.sum()
    last = [p for p, n in zip(pc, held) if n["b"] - n["a"] >= 25][-1:]
    best = []
    for k in range(12):
        rest = np.array([_SITS[(np.arange(12) - k) % 12], _SITS[(np.arange(12) - k - 7) % 12]])
        best.append(float(hist @ (rest[0] + 0.5 * rest[1])) + 0.8 * float(hist[k])
                    + (0.15 if last == [k] else 0))
    return int(np.argmax(best))


def _key_of(held: list[dict]) -> str:
    """The key for the band: the note the singing rests on, minor or major by its sung third. A key
    template alone called a song in D minor "A minor" (.688 against .692), and the band followed."""
    import tune
    sa, w = _drone_note(held), np.zeros(12)
    for n in held:
        w[int(round(n["c"])) % 12] += min(n["b"] - n["a"], 120) ** 1.5
    low, high = w[(sa + 3) % 12], w[(sa + 4) % 12]
    if max(low, high) < 0.02 * w.sum():                        # no third sung: ask the rest
        low, high = w[(sa + 8) % 12] + w[(sa + 10) % 12], w[(sa + 9) % 12] + w[(sa + 11) % 12]
    return f"{tune.NOTES[sa]} {'minor' if low > high else 'major'}"


def op_listen(a: dict) -> dict:
    """Key, tempo and length of a part that is not singing (a guitar, a whole track). CPU."""
    import librosa
    import tune
    y = librosa.load(a["src"], sr=22050, mono=True)[0]
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=1024)) ** 2
    f = np.fft.rfftfreq(4096, 1 / 22050)
    ok = (f > 80) & (f < 2000)
    pc = np.round(69 + 12 * np.log2(f[ok] / 440)).astype(int) % 12
    C = np.sqrt(np.stack([S[ok][pc == k].sum(0) for k in range(12)]))
    tonic, mode = tune.key_of(C.sum(1) + 1e-9 * np.arange(12))
    bpm, steady = tune.tempo_of(y)
    return {"key": f"{tune.NOTES[tonic]} {mode}", "bpm": bpm, "steady": steady,
            "duration_s": round(len(y) / 22050, 2)}


def op_tanpura(a: dict) -> dict:
    """A tanpura drone in the singer's own Sa, made by arithmetic (CPU). The music model does not
    know the instrument (2026-12-26: it came out as a harmonium or a melody), and a drone that is
    not exactly Sa and Pa spoils a song. Four strings, Pa sa sa Sa, plucked in turn; the jawari
    buzz is the bright band of overtones that sweeps down through each ringing note."""
    import soundfile as sf
    sr, n = 48000, int(float(a["seconds"]) * 48000)
    sa = _drone_note(a["held"])
    low = 36 + sa if sa >= 1 else 48                       # C#2 .. C3
    t = np.arange(int(7.0 * sr)) / sr

    def pluck(note, cents):
        f = 440 * 2 ** ((note + cents / 100 - 69) / 12)
        y = np.zeros(len(t))
        for h in range(1, min(40, int(9000 / f)) + 1):
            centre = 3 + 20 * np.exp(-t / 1.3)              # where the buzz sits now
            env = 0.35 / h + 0.5 * np.exp(-0.5 * ((h - centre) / 3.2) ** 2) / h ** 0.45
            y += env * np.exp(-t * (0.42 + 0.018 * h)) * np.sin(
                2 * np.pi * f * h * (1 + 0.00002 * h * h) * t + h * 1.7)
        return y * np.minimum(1, t / 0.012) * np.minimum(1, (t[-1] - t) / 0.4)

    out = np.zeros((n + len(t), 2))
    strings = [(low + 7, 0.0), (low + 12, 1.2), (low + 12, -1.2), (low, 0.0)]
    sound = [pluck(*s) for s in strings]
    gaps, i, at = [1.05, 0.85, 0.85, 1.35], 0, 0.1
    rng = np.random.default_rng(4)
    while at * sr < n:
        k = i % 4
        p, g = int(at * sr), 0.9 + 0.15 * rng.random()
        pan = (0.42, 0.55, 0.47, 0.5)[k]
        out[p:p + len(t), 0] += g * (1 - pan) * sound[k]
        out[p:p + len(t), 1] += g * pan * sound[k]
        at += gaps[k] * (0.98 + 0.04 * rng.random())
        i += 1
    out = out[:n]
    fade = min(n, int(1.5 * sr))
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    dest = Path(a["out_dir"])
    dest.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest / "tanpura.wav"), (out / (np.abs(out).max() + 1e-9) * 0.6).astype(np.float32), sr)
    import tune
    return {"sa": tune.NOTES[sa]}


def op_mix(a: dict) -> dict:
    """The person's voice in front of its band (CPU). Levels are dB against a balanced default."""
    import librosa
    import soundfile as sf
    from pedalboard import (Compressor, HighpassFilter, HighShelfFilter, PeakFilter,
                            Pedalboard, Reverb)
    if a.get("ride"):
        return _mix_whole_band(a)
    sr = 48000
    lead = int(float(a.get("offset_s", 0)) * sr)

    def load(p):
        y, _ = librosa.load(p, sr=sr, mono=False)
        return (np.stack([y, y]) if y.ndim == 1 else y[:2]).astype(np.float32)

    v = load(a["voice"])
    v = np.pad(v, ((0, 0), (lead, 0)))
    stems = [load(s["path"]) for s in a["stems"]]
    n = max([v.shape[1] + int(0.8 * sr)] + [s.shape[1] for s in stems])
    fit = lambda y: np.pad(y, ((0, 0), (0, max(0, n - y.shape[1]))))[:, :n]     # noqa: E731
    wet = float(a.get("reverb", 0.14))
    if a.get("plain"):                                     # an instrument or a whole song: as given
        voice = fit(v)
    else:
        voice = Pedalboard([HighpassFilter(80), Compressor(threshold_db=-20, ratio=2.5, attack_ms=8,
                                                           release_ms=140),
                            HighShelfFilter(7000, 1.5),
                            Reverb(room_size=0.35, damping=0.6, wet_level=wet, dry_level=1 - wet / 2,
                                   width=0.9)])(fit(v), sr)
    voice *= 0.12 / _rms(voice.T) * 10 ** (float(a.get("voice_db", 0)) / 20)
    band = np.zeros((2, n), np.float32)
    quiet = lead                                           # where the first sound is
    room = PeakFilter(2500, -2.5, 0.8)                     # leave the words some space
    for s, y in zip(a["stems"], stems):
        y = Pedalboard([HighpassFilter(45), room])(fit(y), sr)
        on = np.where(np.abs(y[:, :lead]).max(axis=0) > 0.02 * np.abs(y).max())[0]
        quiet = min(quiet, int(on[0]) if len(on) else lead)
        band += y * (0.12 / _rms(y.T, -30) * 10 ** ((float(s["base_db"]) + float(s.get("db", 0))) / 20))
    # The band does not always play an introduction: never start on dead air.
    cut = max(0, quiet - int(0.25 * sr))
    mix = (voice + band)[:, cut:]
    n = mix.shape[1]
    mix *= 0.16 / _rms(mix.T)
    # Round off only the peaks (pedalboard's Limiter also turns everything up by several dB).
    over = np.abs(mix) - 0.7
    mix = np.where(over > 0, np.sign(mix) * (0.7 + 0.26 * np.tanh(over / 0.26)), mix)
    k, j = int(0.02 * sr), int(0.7 * sr)
    mix[:, :k] *= np.linspace(0, 1, k)
    mix[:, -j:] *= np.linspace(1, 0, j) ** 1.5
    out = Path(a["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    sf.write(str(out / "mix.wav"), np.clip(mix.T, -0.99, 0.99), sr)
    _ffmpeg(out / "mix.wav", out / "mix.mp3", extra=("-b:a", "256k"))
    (out / "mix.wav").unlink()
    return {"duration_s": round(n / sr, 2)}


def _mix_whole_band(a: dict) -> dict:
    """The voice over a band that was played in one go (band/worker.py). The band leans back while
    the singing is soft and fills the gaps between lines. This is the mix the owner chose in the
    blind tests (2026-12-27). voice_db / the stems' db are against that balance."""
    import librosa
    import soundfile as sf
    from pedalboard import (Compressor, HighpassFilter, HighShelfFilter, PeakFilter,
                            Pedalboard, Reverb)
    sr, hop = 48000, 480
    lead = int(float(a.get("offset_s", 0)) * sr)
    given = librosa.load(a["voice"], sr=sr, mono=False)[0]
    given = np.pad(np.stack([given] * 2) if given.ndim == 1 else given[:2], ((0, 0), (lead, 0)))
    dry = given.mean(axis=0)

    def load(p):
        y = librosa.load(p, sr=sr, mono=False)[0]
        y = np.stack([y, y]) if y.ndim == 1 else y[:2]
        left, right = [float(np.sqrt(np.mean(c ** 2))) + 1e-9 for c in y]
        lean = 20 * math.log10(left / right)
        if abs(lean) > 6:                                      # all in one ear: centre it
            y = np.stack([y[0 if left > right else 1]] * 2)
        elif abs(lean) > 1:
            y = np.stack([y[0] * math.sqrt(right / left), y[1] * math.sqrt(left / right)])
        return y.astype(np.float32)

    stems = [load(s["path"]) for s in a["stems"]]
    n = max([len(dry) + int(0.8 * sr)] + [s.shape[1] for s in stems])
    fit = lambda y: np.pad(y, ((0, 0), (0, n - y.shape[1])))                    # noqa: E731
    voice = Pedalboard([HighpassFilter(80), Compressor(-22, 2.5, 8, 140), PeakFilter(300, -1.5, 1),
                        HighShelfFilter(8000, 1.5),
                        Reverb(room_size=0.45, damping=0.6, wet_level=0.13, dry_level=0.93,
                               width=0.9)])(fit(np.stack([dry, dry]).astype(np.float32)), sr) \
        if not a.get("plain") else fit(given)                  # an instrument stays as they played it
    voice *= 0.12 / _rms(voice.T) * 10 ** (float(a.get("voice_db", 0)) / 20)
    # How loudly they sing, over about 3 s, and where they pause.
    frames = np.array([np.sqrt(np.mean(dry[i:i + hop] ** 2)) for i in range(0, len(dry), hop)])
    k = np.hanning(301) / np.hanning(301).sum()
    loud = 20 * np.log10(np.sqrt(np.convolve(frames ** 2, k, "same")) + 1e-4)[:len(frames)]
    ride = np.clip((loud - np.percentile(loud, 70)) * 0.35, -4, 1.5)
    k = np.hanning(41) / np.hanning(41).sum()
    singing = np.convolve((frames > 10 ** (-32 / 20)).astype(float), k, "same")[:len(frames)]
    gain = 10 ** ((ride + 1.5 * (1 - singing)) / 20)
    gain = np.interp(np.arange(n), np.arange(len(gain)) * hop, gain).astype(np.float32)
    band = np.zeros((2, n), np.float32)
    for s, y in zip(a["stems"], stems):
        y = Pedalboard([HighpassFilter(40), PeakFilter(2500, -2.5, 0.8)])(fit(y), sr)
        band += y * (0.12 / _rms(y.T, -30) * 10 ** ((float(s["base_db"]) + float(s.get("db", 0))) / 20))
    band *= gain
    mix = voice + band
    on = np.where(np.abs(band).max(axis=0) > 0.01)[0]          # never start on dead air
    first = min(int(on[0]) if len(on) else lead, lead)
    mix = mix[:, max(0, first - sr // 4):]
    mix *= 0.14 / _rms(mix.T)
    over = np.abs(mix) - 0.7
    mix = np.where(over > 0, np.sign(mix) * (0.7 + 0.26 * np.tanh(over / 0.26)), mix)
    k = int(0.02 * sr)
    mix[:, :k] *= np.linspace(0, 1, k)
    mix[:, -sr:] *= np.linspace(1, 0, sr) ** 1.5
    out = Path(a["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    sf.write(str(out / "mix.wav"), np.clip(mix.T, -0.99, 0.99), sr)
    _ffmpeg(out / "mix.wav", out / "mix.mp3", extra=("-b:a", "256k"))
    (out / "mix.wav").unlink()
    return {"duration_s": round(mix.shape[1] / sr, 2)}


OPS = {"clean": op_clean, "prepare": op_prepare, "train_slice": op_train_slice,
       "finalize": op_finalize, "resing": op_resing, "convert": op_convert,
       "separate": op_separate, "tune": op_tune, "fit": op_fit, "listen": op_listen, "tanpura": op_tanpura, "mix": op_mix}

if __name__ == "__main__":
    op, args_path, result_path = sys.argv[1], sys.argv[2], sys.argv[3]
    args = json.loads(Path(args_path).read_text())
    try:
        result = {"ok": True, "result": OPS[op](args)}
    except Exception as exc:                                   # noqa: BLE001
        import traceback
        traceback.print_exc()
        text = f"{type(exc).__name__}: {exc}"
        oom = "out of memory" in text.lower() or "outofmemory" in text.lower()
        result = {"ok": False, "error": text[:800], "oom": oom}
    Path(result_path).write_text(json.dumps(result))
    sys.stdout.flush()
    os._exit(0)
