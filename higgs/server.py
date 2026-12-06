"""Higgs TTS 3 for Story Studio: a character's cloned voice, performed with emotion.

Chosen 2026-11-30 by the person after a listening bake-off ("higgs is best!", "even hindi was
good by higgs"): on the roast's jokes, cloning the same voice sample, Higgs moved 7.2-9.3
semitones (VoxCPM2 5.6, Qwen clone 3.3) with speaker similarity 0.94-0.96 (VoxCPM2 0.90).

Model: bosonai/higgs-audio-v3-tts-4b, run with the native PyTorch implementation from the
Higgs_v3-TTS-ComfyUI node (vendor/native.py; its prompt layout matches the official
sglang-omni code). ~9 GB on the card, ~0.35x real time on the 4090.

Same contract as the studio's other speech engines:
- POST /clone (form): text, reference_audio (wav), reference_text, language, instruct (a short
  plain-words direction), beats (JSON [{text, instruct, pause}]), takes (1-3), seed, keep
  -> audio/wav, X-TTS-Duration-S.
- The model loads on first use and is dropped after every render unless `keep` (more lines
  are coming); out of GPU memory -> 503 so the studio's queue tries again later.

Directions are free text from the studio's planner ("Mock outrage, loud and fast"); they are
turned into Higgs's own tags here (to_tags). `pitch_high` is never used: in the bake-off it threw
"rising pitch" into a falsetto (~370 Hz for a 161 Hz voice); "rising/high" maps to
expressive_high instead, and takes that rise more than 4 semitones above the voice are dropped.
"""
from __future__ import annotations

import asyncio
import gc
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

import native as N            # vendor/native.py (Higgs_v3-TTS-ComfyUI, Apache-2.0)

log = logging.getLogger("higgs")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = FastAPI(title="studio higgs tts")

W = Path(os.getenv("HIGGS_WEIGHTS", "/weights"))
SR = 24000
TIMEOUT = int(os.getenv("HIGGS_TIMEOUT_S", "600"))
MAX_CHARS = 1500
MAX_REF_BYTES = 20 * 1024 * 1024
MAX_REF_S = 30.0


class GpuBusy(Exception):
    pass


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.bundle = None

    def _load(self):
        if self.bundle is None:
            t = time.time()
            dev, dt = torch.device("cuda"), torch.bfloat16
            model = N.build_native_model(N.read_config(W), dt, "sdpa")
            N.load_native_weights(model, W, dev, dt)
            codec = N.HiggsAudioCodec.from_pretrained(W, device=dev, dtype=dt)
            tok = N.load_tokenizer(W)
            import types
            self.bundle = types.SimpleNamespace(model=model, codec=codec, tokenizer=tok, attention="sdpa")
            log.info("loaded in %.1fs, %.0f MB", time.time() - t, torch.cuda.memory_allocated() / 2 ** 20)
        return self.bundle

    def drop(self):
        self.bundle = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, fn, keep: bool = False):
        self.last = time.time()
        with self.lock:
            try:
                return fn(self._load())
            except Exception as exc:                           # noqa: BLE001
                if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower():
                    log.warning("out of GPU memory; unloading")
                    self.drop()
                    raise GpuBusy()
                raise
            finally:
                self.last = time.time()
                if not keep:
                    self.drop()

    def sweep(self):
        """Give the card back completely when idle. Kept loaded for a batch and nobody came back:
        unload after a minute. And once the GPU has been used at all, leave the process after
        20 idle seconds: the CUDA context alone holds ~0.9 GB, which put free memory just under
        the studio planner's 21.5 GB and held up an assistant turn (2026-11-30). Docker restarts
        the service (restart: unless-stopped) without touching the GPU until the next clip --
        the same pattern as the music service."""
        while True:
            time.sleep(5)
            idle = time.time() - getattr(self, "last", time.time())
            if not self.lock.acquire(blocking=False):
                continue
            try:
                if self.bundle is not None and idle > 60:
                    log.info("idle with the model loaded; unloading")
                    self.drop()
                if self.bundle is None and torch.cuda.is_initialized() and idle > 20:
                    log.info("idle; exiting to release the GPU context")
                    logging.shutdown()
                    os._exit(0)
            finally:
                self.lock.release()


E = Engine()
threading.Thread(target=E.sweep, daemon=True).start()

# --------------------------------------------------------------------------- directions -> tags

EMOTIONS = [  # first match in the direction wins (order = how specific the word is)
    (r"mock|sarcas|smug|teas|cheek|smirk|playful|amus|wry|gleeful|giggl|laugh", "amusement"),
    (r"incredul|disbelief|surpris|shock|astonish|amazed|stunned", "surprise"),
    (r"outrag|angr|furious|indignant|irritat|annoy|exasperat|fum|rage|snap", "anger"),
    (r"thrill|elat|joy|delight|ecstatic|overjoy|happy|cheer", "elation"),
    (r"excit|enthus|eager|energetic|pumped|hype", "enthusiasm"),
    (r"proud|boast|confident|swagger|triumph", "pride"),
    (r"determin|firm|resolute|steely|insist", "determination"),
    (r"tender|loving|affection|fond|warm(?!ing)|sweet|caring", "affection"),
    (r"reliev", "relief"),
    (r"wistful|longing|yearn|nostalg", "longing"),
    (r"thought|reflect|ponder|contempl|musing|pensive", "contemplation"),
    (r"confus|puzzl|baffl|bewild|unsure", "confusion"),
    (r"awe|wonder|marvel", "awe"),
    (r"scar|afraid|fear|anxious|nervous|panic|terrif|tense|uneasy", "fear"),
    (r"disgust|revolt|gross|repuls", "disgust"),
    (r"bitter|resent|sour|grudg", "bitterness"),
    (r"sad|melanchol|sorrow|grie|tearful|weep|mourn|hurt|wounded|heartbroken", "sadness"),
    (r"asham|sheepish|embarrass|guilty", "shame"),
    (r"helpless|defeat|despair|resign|weary|exhausted|tired", "helplessness"),
    (r"calm|content|relaxed|serene|gentle|soothing|patient|easy", "contentment"),
]


def to_tags(direction: str, pace_only: bool = False) -> str:
    """A plain-words direction -> Higgs sentence-level tags (at most one of each kind).
    pace_only: just the speed tag -- the last try for a beat that keeps leaving the voice."""
    d = (direction or "").lower()
    if not d.strip():
        return ""
    if pace_only:
        for pat, tag in ((r"very fast|rapid[- ]fire|rattl|breathless", "speed_very_fast"),
                         (r"fast|quick|rapid|brisk|(?<!un)rush|(?<!un)hurri", "speed_fast"),
                         (r"very slow|drawn[- ]out", "speed_very_slow"),
                         (r"slow|unhurried|measured|deliberate|lingering", "speed_slow")):
            if re.search(pat, d):
                return f"<|prosody:{tag}|>"
        return ""
    tags = []
    if re.search(r"whisper|hushed|under (his|her|their) breath", d):
        tags.append("<|style:whispering|>")
    elif re.search(r"shout|yell|scream|bellow", d):
        tags.append("<|style:shouting|>")
    elif re.search(r"\bsing|sung|chant", d):
        tags.append("<|style:singing|>")
    for pat, emo in EMOTIONS:
        if re.search(pat, d):
            tags.append(f"<|emotion:{emo}|>")
            break
    if re.search(r"very fast|rapid[- ]fire|rattl|breathless", d):
        tags.append("<|prosody:speed_very_fast|>")
    elif re.search(r"fast|quick|rapid|brisk|(?<!un)rush|(?<!un)hurri", d):
        tags.append("<|prosody:speed_fast|>")
    elif re.search(r"very slow|drawn[- ]out", d):
        tags.append("<|prosody:speed_very_slow|>")
    elif re.search(r"slow|unhurried|measured|deliberate|lingering", d):
        tags.append("<|prosody:speed_slow|>")
    if re.search(r"low pitch|low voice|deep|lower|growl", d):
        tags.append("<|prosody:pitch_low|>")
    if re.search(r"flat|dry|deadpan|monoton|subdued|restrained|quiet|muted|understated", d):
        tags.append("<|prosody:expressive_low|>")
    elif re.search(r"lively|animated|expressive|exaggerat|big|dramatic|rising|high pitch|loud|over the top", d):
        tags.append("<|prosody:expressive_high|>")
    return "".join(tags)


_SFX = [(re.compile(r"(?<![\w>])((?:ha(?:ha)+|ha|heh|hehe|hah)[!.,]?)(?=\s|$)", re.I), "laughter"),
        (re.compile(r"(?<![\w>])((?:ugh|haah|sigh)[!.,]?)(?=\s|$)", re.I), "sigh")]


def with_sfx(text: str) -> str:
    """A written laugh or sigh gets Higgs's sound-effect tag in front (the card: pair every
    sfx tag with its onomatopoeia)."""
    for pat, tag in _SFX:
        text = pat.sub(lambda m: f"<|sfx:{tag}|>{m.group(1)}", text, count=2)
    return text


# --------------------------------------------------------------------------- synthesis

def _ref(path: str) -> dict:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return {"waveform": torch.from_numpy(wav[: int(MAX_REF_S * sr)]).view(1, 1, -1), "sample_rate": sr}


def _gen(b, text: str, ref: dict, ref_text: str, seed: int, temperature: float = 0.5) -> np.ndarray:
    # 2026-12-05: the caller's temperature is used (it was fixed at 0.8, so the studio's 0.7
    # never reached the model).
    out = N.generate_higgs_audio(b, text=text, reference_audio=ref, reference_audio_path="",
                                 reference_text=ref_text or "", max_new_tokens=2048,
                                 temperature=float(temperature),
                                 top_p=0.95, top_k=50, seed=int(seed), trim_reference_audio=True,
                                 silence_threshold_db=-42.0, max_reference_seconds=MAX_REF_S)
    return out["waveform"].view(-1).float().numpy()


def _f0(y: np.ndarray, sr: int = SR) -> np.ndarray:
    import librosa
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f0, voiced, _ = librosa.pyin(y16, fmin=60, fmax=500, sr=16000, frame_length=1024)
    return f0[voiced & ~np.isnan(f0)]


# The voice's band (2026-12-05): "Should Billionaires Exist?" -- Abhay (116 Hz) came out at +9 and
# +15..+18 semitones on two lines because BOTH takes were out of range and the closest was kept
# anyway. A take outside this band is never accepted while another round can still be tried.
BAND_UP, BAND_DOWN = 3.0, -6.0


def _best(takes: list[np.ndarray], ref_hz: float | None) -> tuple[np.ndarray, bool, float]:
    """The liveliest take that is still the character's voice: not much longer than the
    others (looping), and not more than 4 semitones ABOVE the voice (falsetto). Going lower is
    allowed: "dry and flat, low pitch" beats sit well under the voice's usual pitch."""
    mid = sorted(len(t) for t in takes)[len(takes) // 2]
    ok = [t for t in takes if len(t) <= mid * 1.35] or takes
    scored = []
    for t in ok:
        f0 = _f0(t)
        live = float(np.std(12 * np.log2(f0 / np.median(f0)))) if f0.size >= 10 else 0.0
        up = 12 * np.log2(np.median(f0) / ref_hz) if (ref_hz and f0.size >= 10) else 0.0
        scored.append((live, up, t))
    good = [x for x in scored if BAND_DOWN <= x[1] <= BAND_UP]
    log.info("takes: liveliness %s, semitones above the voice %s",
             ", ".join(f"{x[0]:.2f}" for x in scored), ", ".join(f"{x[1]:.1f}" for x in scored))
    if good:
        best = max(good, key=lambda x: x[0])
        return best[2], True, best[1]
    best = min(scored, key=lambda x: abs(x[1]))
    return best[2], False, best[1]


def _perform(b, beats: list[dict], ref_path: str, ref_text: str, n: int, base: int,
             temperature: float = 0.5) -> tuple[np.ndarray, int]:
    """Each beat in the reference voice. A beat whose takes all leave the voice's band is tried
    again: lower temperature and new seeds, then without the expressive tags (pace kept). Only
    if every round misses is the closest take kept -- and counted, so the studio can flag it."""
    ref = _ref(ref_path)
    f0 = _f0(ref["waveform"].view(-1).numpy(), ref["sample_rate"])
    ref_hz = float(np.median(f0)) if f0.size >= 10 else None
    pieces, off = [], 0
    for k, beat in enumerate(beats):
        if k:
            pieces.append(np.zeros(int((beat["pause"] or 0.12) * SR), dtype=np.float32))
        said = with_sfx(beat["text"])
        rounds = [(to_tags(beat["instruct"]), temperature),
                  (to_tags(beat["instruct"]), max(0.3, temperature - 0.2)),
                  (to_tags(beat["instruct"], pace_only=True), 0.35)]
        tried = []
        for r, (tags, temp) in enumerate(rounds):
            takes = [_gen(b, tags + said, ref, ref_text, base + 1000 * k + 101 * i + 7919 * r, temp)
                     for i in range(n)]
            take, ok, up = _best(takes, ref_hz)
            tried.append((abs(up), take))
            if ok or ref_hz is None:
                break
            log.warning("beat %d off the voice (%+.1f st) in round %d; trying again", k, up, r + 1)
        else:
            off += 1
            take = min(tried, key=lambda x: x[0])[1]
            log.warning("beat %d stayed off the voice after %d rounds; kept the closest", k, len(rounds))
        pieces.append(take)
    out = np.concatenate(pieces) if pieces else np.zeros(SR, dtype=np.float32)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    return (out * (0.98 / peak) if peak > 0.99 else out), off


def _beats(raw: str | None, text: str, instruct: str | None) -> list[dict]:
    items = []
    if raw:
        try:
            items = json.loads(raw)
        except ValueError:
            raise HTTPException(422, "beats must be JSON: [{text, instruct, pause}]")
    out = []
    for x in items if isinstance(items, list) else []:
        t = " ".join(str((x or {}).get("text") or "").split())
        if t:
            out.append({"text": t[:800], "instruct": str(x.get("instruct") or "")[:200],
                        "pause": max(0.0, min(2.0, float(x.get("pause") or 0)))})
    if not out:
        t = " ".join((text or "").split())
        if not t:
            raise HTTPException(422, "text is empty")
        out = [{"text": t, "instruct": instruct or "", "pause": 0.0}]
    if sum(len(x["text"]) for x in out) > MAX_CHARS:
        raise HTTPException(413, f"text is over {MAX_CHARS} characters")
    return out[:12]


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": "higgs-audio-v3-tts-4b", "loaded": E.bundle is not None,
            "weights": (W / "config.json").exists()}


@app.post("/unload")
def unload():
    with E.lock:
        E.drop()
    return {"ok": True}


@app.post("/clone")
async def clone(text: str = Form(""), reference_audio: UploadFile = File(...),
                reference_text: str | None = Form(None), language: str = Form("English"),
                instruct: str | None = Form(None), beats: str | None = Form(None),
                takes: int = Form(2), seed: int | None = Form(None), keep: bool = Form(False),
                mode: str | None = Form(None), temperature: float | None = Form(None)):
    """The reference clip's voice saying the text (or the beats), with each direction.
    `language` is accepted for the common contract; Higgs reads the language from the text."""
    parts = _beats(beats, text, instruct)
    raw = await reference_audio.read(MAX_REF_BYTES + 1)
    if len(raw) > MAX_REF_BYTES:
        raise HTTPException(413, "the reference clip is over 20 MB")
    n = max(1, min(3, int(takes or 1)))
    base = int(seed) if seed is not None else int.from_bytes(os.urandom(3), "big")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ref.wav")
        try:
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        except Exception:                                      # noqa: BLE001
            raise HTTPException(415, "the reference clip is not readable audio (send wav)")
        if len(wav) < sr:
            raise HTTPException(422, "the reference clip is shorter than a second")
        sf.write(path, wav, sr)
        try:
            out = await asyncio.wait_for(asyncio.to_thread(
                E.run, lambda b: _perform(b, parts, path, reference_text or "", n, base,
                                          float(temperature) if temperature else 0.5), keep), TIMEOUT)
        except GpuBusy:
            raise HTTPException(503, "the GPU is busy right now; try again in a few minutes")
        except asyncio.TimeoutError:
            raise HTTPException(504, f"speech took longer than {TIMEOUT}s")
        except HTTPException:
            raise
        except Exception as exc:                               # noqa: BLE001
            log.exception("render failed")
            raise HTTPException(500, f"render failed: {type(exc).__name__}: {exc}")
    out, off = out
    buf = io.BytesIO()
    sf.write(buf, out, SR, format="WAV")
    return Response(buf.getvalue(), media_type="audio/wav",
                    headers={"X-TTS-Duration-S": f"{len(out) / SR:.3f}", "X-TTS-Off-Voice": str(off)})
