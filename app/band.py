"""One whole band round a person's singing, played by DiffSynth-Music (band/ in this repo).

Used by app/sing.py (the studio) and by build_band in ~/batiyao-mcp (the Batiyao engine), so both
sound alike. The caller holds the GPU turn, and takes qwen4 off the card before `play`.

Owner's blind tests, 2026-12-27: this beat ACE-Step building one instrument at a time, and the
same words with another seed differ a lot -- so several takes are made and the person chooses.
What mattered in the words: slow and spacious unless asked otherwise, no "lively groove", and the
key always given (the engine silently assumes 100 bpm and B minor).
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import httpx

from app import gpuqueue
from app.config import cfg

log = logging.getLogger("studio.band")

MODEL = "DiffSynth-Music"
STYLES = {"auto": "Auto: listen to my song and choose",
          "indian": "Indian: harmonium, tabla, bansuri",
          "filmi": "Filmi: piano, guitar, strings, bansuri"}
LEAD_S, TAIL_S = 4.0, 3.0            # room the band may use before and after the singing
BAND_DB = -6.0                       # under the voice; the balance chosen in the tests
STEADY = 0.2                         # tune.tempo_of: above this the singing keeps a beat
PACE = {"slow": 62, "medium": 84, "fast": 112}
TESTED = {
    "indian": "A slow, intimate Hindi romantic ballad led by a tender solo voice, with warm "
              "harmonium chords, soft sparse tabla and a breathy bansuri flute answering between "
              "the vocal lines. Spacious, gentle, acoustic, warm studio recording.",
    "filmi": "A slow, tender Bollywood love ballad led by an intimate solo voice, with soft felt "
             "piano, warm fingerpicked acoustic guitar, lush quiet strings and a breathy bansuri "
             "flute between the vocal lines. Spacious, emotional, warm studio recording.",
    "western": "A slow, tender acoustic ballad led by an intimate solo voice, with warm "
               "fingerpicked acoustic guitar, soft felt piano, quiet strings and light brushed "
               "drums. Spacious, emotional, warm studio recording."}
_PALETTE = {"indian": "The band is Indian: warm harmonium, soft tabla and bansuri, unless they "
                      "name other instruments.",
            "filmi": "The band is a Hindi film orchestra: soft piano, fingerpicked acoustic "
                     "guitar, quiet strings and bansuri, unless they name other instruments.",
            "auto": "Choose the band that suits the song's language, words and mood. A Hindi song "
                    "wants an Indian or Hindi film band; do not force one on a Western song."}


class Unplayable(RuntimeError):
    """The band could not be made; the message is for the person."""


def _indian(words: str) -> bool:
    return any("\u0900" <= ch <= "\u0dff" or "\u0600" <= ch <= "\u06ff" for ch in words)


async def arrange(ask, mood: str, words: str, heard: dict, style: str = "auto",
                  wants: list[str] | None = None) -> dict:
    """What to tell the band: {prompt, bpm, key, why, tuning, block}. `ask` is the caller's qwen4
    call (system, user, schema, temperature). Without an answer, the tested words are used."""
    steady = (heard.get("steady") or 0) > STEADY and heard.get("bpm")
    system = (
        "You are a music arranger. Someone recorded themselves singing with no music, and a band "
        "will be played round that recording. Write the band's description for a music model.\n"
        "`prompt`: English, 30-60 words, in exactly the shape of these examples: tempo and mood, "
        "the genre, 'led by a ... solo voice', then 'with' and 3-4 instruments, each with one or "
        "two words on how it plays, then a few words on the sound.\n"
        f"Example 1: {TESTED['indian']}\nExample 2: {TESTED['filmi']}\n"
        "Rules: every instrument they name must be in it, and nothing they said they do not want. "
        "Keep the instruments soft and sparse behind the voice, playing between its lines; busy, "
        "driving, bouncing or lively playing only when they ask for an upbeat song or the singing "
        "is fast. Never quote the lyrics, never mention an artist, a key, a tempo number, a choir "
        f"or a second singer. {_PALETTE.get(style, _PALETTE['auto'])}\n"
        "`pace`: how fast the song should feel. `why`: one short friendly sentence to the singer, "
        "in plain English, about the band you chose. `tuning` is about their singing: 'natural' "
        "unless they say otherwise; 'light' for barely any; 'strong' for obvious autotune; 'off' "
        "if they want the voice left as it is. `block` is 'minor_sexual' only for sexual content "
        "about children, else 'none'.")
    user = (f"What they asked for: {mood[:1500] or '(nothing said)'}\n"
            + (f"Instruments they want: {', '.join(wants)}\n" if wants else "")
            + f"Words sung (may contain mistakes): {words[:800] or '(not clear)'}\n"
            f"Length {heard.get('duration_s')} s. "
            + (f"They keep a steady beat of about {heard['bpm']:.0f} a minute." if steady
               else "They sing in free, unhurried time."))
    schema = {"type": "object", "properties": {
        "block": {"type": "string", "enum": ["none", "minor_sexual"]},
        "prompt": {"type": "string"}, "pace": {"type": "string", "enum": list(PACE)},
        "why": {"type": "string"},
        "tuning": {"type": "string", "enum": ["natural", "light", "strong", "off"]}},
        "required": ["block", "prompt", "pace", "why", "tuning"]}
    try:
        got = await ask(system, user, schema, 0.4) or {}
    except Exception as exc:                                   # noqa: BLE001
        log.warning("arranging failed (%s); using the tested words", type(exc).__name__)
        got = {}
    prompt = str(got.get("prompt") or "").strip()[:900]
    if len(prompt) < 40:
        kind = style if style in TESTED else ("filmi" if _indian(words) else "western")
        prompt = TESTED[kind]
        if wants:
            prompt += f" Featuring {', '.join(wants).lower()}."
        if mood:
            prompt += f" {mood[:300]}"
    if not steady and "rubato" not in prompt.lower():
        prompt += " Rubato, following the singer."
    return {"prompt": prompt, "key": heard.get("key") or "C major",
            "bpm": round(heard["bpm"]) if steady else PACE.get(got.get("pace"), PACE["slow"]),
            "steady": bool(steady), "why": str(got.get("why") or "").strip()[:300],
            "tuning": got.get("tuning") or "natural", "block": got.get("block") or "none"}


async def play(job: str, voice_wav: bytes, plan: dict, seeds: list[int], dest: Path,
               names: list[str], timeout: float = 1300.0) -> list[dict]:
    """The takes, saved in `dest` as `names` (flac, the band alone, LEAD_S before the voice)."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                r = await client.post(f"{cfg.BAND_URL}/band", files={
                    "voice": ("voice.wav", voice_wav, "audio/wav")}, data={"spec": json.dumps(
                        {"job": job, "seeds": seeds, **{k: plan[k] for k in ("prompt", "bpm", "key")}})})
                if r.status_code == 503:
                    raise gpuqueue.Busy()
                if r.status_code != 200:
                    log.error("the band failed: %s", r.text[:400])
                    raise Unplayable("the band could not be played; please try again")
                got = r.json()
                log.info("band %s: %s", job, {k: v for k, v in got.items() if k != "takes"})
                for take, name in zip(got["takes"], names):
                    a = await client.get(f"{cfg.BAND_URL}/out/{job}/{take['file']}")
                    a.raise_for_status()
                    (dest / name).write_bytes(a.content)
                return got["takes"]
            finally:
                try:                                           # also stops it if we were cancelled
                    await client.delete(f"{cfg.BAND_URL}/out/{job}", timeout=30.0)
                except httpx.HTTPError:
                    pass
    except (httpx.ConnectError, httpx.RemoteProtocolError):
        raise gpuqueue.Busy()
    except httpx.HTTPError as exc:
        raise Unplayable(f"the band service did not answer ({type(exc).__name__})")


def seeds(n: int, first: int | None = None) -> list[int]:
    rng = random.Random(first) if first is not None else random.SystemRandom()
    return ([first] if first is not None else []) + \
        [rng.randrange(2 ** 31) for _ in range(n - (first is not None))]
