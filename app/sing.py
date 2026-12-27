"""Sing it yourself (music task my_voice): the person's own voice, gently tuned, with a band.

2026-12-26, the owner: "i simply want to give a song in my own voice ... complimentary music,
autotune on my voice (do not completely change the voice), help me choose the instruments
(including indian classical) with an option of auto".

1. The voice service cleans the recording and tunes it (rvc/tune.py): the person's own sound with
   its pitch moved. No voice model touches it, and the finished song carries that recording.
2. DiffSynth-Music plays a whole band round it (app/band.py), three times. Takes differ a lot, so
   the person listens and keeps one, or asks for three more. (Until 2026-12-27 ACE-Step added one
   instrument at a time; the owner disliked it, and chose this in blind tests.)
3. The mix is done on the CPU from kept parts, so levels can be changed at once afterwards. Songs
   from before keep their instrument stems and their own sliders (`band` in result_meta; new ones
   have `takes`).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

import httpx
from fastapi import HTTPException

from app import auth, band, db, gpuqueue
from app.config import cfg
from app.instruments import INSTRUMENTS, MAX_PICKED

log = logging.getLogger("studio.sing")

TASK = "my_voice"
TUNING = {"light": "Light — only the clearly off notes",
          "natural": "Natural — in tune, still sounds like you",
          "strong": "Strong — every note on pitch",
          "off": "Off — not tuned, only matched to the band"}
MIN_S, MAX_S = 8, 300
TAKES = 3                            # made at a time
MAX_TAKES = 12                       # per song, for accounts with limits
WORDS_S, WORDS_WAIT_S = 30, 60
MIN_DB, MAX_DB = -18.0, 12.0


def folder(row) -> Path:
    return cfg.music_dir / row["user_id"] / f"{row['id']}.band"


def check(instruments: list[str], tuning: str | None, style: str | None = None
          ) -> tuple[list[str], str, str]:
    style = style or "auto"
    if style not in band.STYLES:
        raise HTTPException(400, f"band_style must be one of {', '.join(band.STYLES)}")
    tuning = tuning or "natural"
    if tuning not in TUNING:
        raise HTTPException(400, f"tuning must be one of {', '.join(TUNING)}")
    keys = [k for k in dict.fromkeys(instruments or []) if k and k != "auto"]
    bad = [k for k in keys if k not in INSTRUMENTS]
    if bad:
        raise HTTPException(400, f"unknown instrument {bad[0]}; choose from: {', '.join(INSTRUMENTS)}"
                                 " -- or none, and the studio chooses")
    if len(keys) > MAX_PICKED:
        raise HTTPException(400, f"choose up to {MAX_PICKED} instruments")
    return keys, tuning, style


async def _ffmpeg(*args: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-v", "error", "-y", *args, stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE)
    _, err = await proc.communicate()
    if proc.returncode:
        raise RuntimeError(f"could not process the audio: {err.decode()[-200:]}")


def _say(music_id: str, message: str) -> None:
    db.run("UPDATE music SET message=?, updated_at=? WHERE id=?", (message, db.now(), music_id))


# --------------------------------------------------------------------------- the words

async def _words(src: Path) -> str:
    """The first half minute of words, for choosing the band only. CPU Whisper took over 90 s
    on a whole 44 s song, so it gets a short clip, a time limit, and runs beside the tuning."""
    from app import music
    try:
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.wav"
            await _ffmpeg("-i", str(src), "-t", str(WORDS_S), "-af", "loudnorm=I=-18:TP=-2",
                          "-ac", "1", "-ar", "16000", str(clip))
            return await asyncio.wait_for(music.transcribe_source(clip.read_bytes()), WORDS_WAIT_S)
    except (HTTPException, RuntimeError, asyncio.TimeoutError) as exc:
        log.info("no words for choosing the band (%s)", type(exc).__name__)
        return ""


# --------------------------------------------------------------------------- the job

async def _mix_parts(music_id: str, where: Path, parts: list[tuple[str, float, float]],
                     voice_db: float, out: Path, **more) -> None:
    """Voice + (file, base_db, db) parts -> `out`. CPU, a few seconds."""
    from app import voices
    spec = {"voice_db": voice_db, "offset_s": band.LEAD_S,
            "stems": [{"base_db": base, "db": db_} for _, base, db_ in parts], **more}
    files = [("voice", ("voice.flac", (where / "voice.flac").read_bytes(), "audio/flac"))]
    files += [("stems", (name, (where / name).read_bytes(), "audio/flac")) for name, _, _ in parts]
    job = "mix_" + music_id.split("_", 1)[-1]
    await voices._rvc("POST", "/mix", timeout=400.0, files=files,
                      data={"job": job, "spec": json.dumps(spec)})
    with tempfile.TemporaryDirectory(dir=where) as tmp:
        if not await voices._rvc_fetch(job, ["mix.mp3"], Path(tmp)):
            raise RuntimeError("the mix gave no audio")
        os.replace(Path(tmp) / "mix.mp3", out)


async def _mix_stems(music_id: str, where: Path, stems: list[dict], voice_db: float) -> None:
    """A song from before 2026-12-27, one stem per instrument."""
    await _mix_parts(music_id, where, [(f"{b['key']}.flac", b["base_db"], b["db"])
                                       for b in stems if not b.get("muted")],
                     voice_db, where.parent / f"{music_id}.mp3")


async def _mix_take(music_id: str, where: Path, n: int, voice_db: float, band_db: float) -> None:
    await _mix_parts(music_id, where, [(f"take{n}.flac", band.BAND_DB, band_db)], voice_db,
                     where / f"take{n}.mp3", ride=True)


async def _tune(music_id: str, src: Path, level: str, where: Path) -> dict:
    from app import voices
    job = "tun_" + music_id.split("_", 1)[-1]
    try:
        heard = await voices._rvc("POST", "/tune", timeout=1000.0, data={"job": job, "level": level},
                                  files={"file": ("in.wav", src.read_bytes(), "audio/wav")})
    except RuntimeError as exc:
        if "NOVOICE" in str(exc):
            raise RuntimeError(str(exc).split("NOVOICE", 1)[1].strip().capitalize()
                               + ". Record closer to the microphone, in a quiet room.")
        raise
    heard.pop("held", None)
    if not await voices._rvc_fetch(job, ["voice.wav"], where):
        raise RuntimeError("the voice service gave no tuned voice")
    await _ffmpeg("-i", str(where / "voice.wav"), str(where / "voice.flac"))
    (where / "voice.wav").unlink()
    return heard


async def _play(music_id: str, where: Path, plan: dict, old: list[dict], first_seed=None
                ) -> list[dict]:
    """TAKES more takes, played and mixed, after the `old` ones."""
    context = where / "context.wav"
    await _ffmpeg("-i", str(where / "voice.flac"), "-af",
                  f"adelay={int(band.LEAD_S * 1000)}:all=1,apad=pad_dur={band.TAIL_S}",
                  "-ac", "2", "-ar", "48000", str(context))
    start = max([t["n"] for t in old] or [0]) + 1
    _say(music_id, f"playing {TAKES} takes of the band")
    got = await band.play("band_" + music_id.split("_", 1)[-1], context.read_bytes(), plan,
                          band.seeds(TAKES, first_seed), where,
                          [f"take{start + i}.flac" for i in range(TAKES)])
    _say(music_id, "mixing")
    new = [{"n": start + i, "seed": t["seed"]} for i, t in enumerate(got)]
    for t in new:
        await _mix_take(music_id, where, t["n"], 0.0, 0.0)
    return old + new


def _use(where: Path, music_id: str, n: int) -> Path:
    """Take n becomes the song."""
    path = where.parent / f"{music_id}.mp3"
    tmp = where / "song.tmp"
    shutil.copyfile(where / f"take{n}.mp3", tmp)
    os.replace(tmp, path)
    return path


async def run(row, p: dict) -> None:
    from app import lyricist, music
    music_id = row["id"]
    where = folder(row)
    src = music._input_path(music_id, "src")
    listening = None
    more = bool(p.get("more"))
    try:
        if more:
            result = music.meta(row)
            await lyricist.free_card()
            result["takes"] = await _play(music_id, where, result["plan"], result["takes"])
            path, new = Path(row["path"]), len(result["takes"]) - TAKES
            result["note"] = f"Takes {new + 1} to {len(result['takes'])} are new."
        else:
            shutil.rmtree(where, ignore_errors=True)
            where.mkdir(parents=True)
            if not p.get("lyrics"):
                listening = asyncio.create_task(_words(src))
            _say(music_id, "cleaning and tuning your voice")
            heard = await _tune(music_id, src, p["tuning"], where)
            await _ffmpeg("-i", str(src), str(where / "original.flac"))
            _say(music_id, "listening to the song to choose the band")
            words = p.get("lyrics") or (await listening if listening else "")
            if p.get("bpm"):                               # they know their tempo: believe them
                heard.update(bpm=float(p["bpm"]), steady=1.0)
            wants = [INSTRUMENTS[k]["label"] for k in p["band"]]
            try:
                plan = await band.arrange(lyricist._ask, p.get("style") or "", words, heard,
                                          p.get("band_style") or "auto", wants)
            finally:
                await lyricist.free_card()
            if plan["block"] != "none":
                raise RuntimeError("the studio does not make this")
            if p.get("key"):
                plan["key"] = _key(p["key"], plan["key"])
            takes = await _play(music_id, where, plan, [], p.get("seed"))
            path = _use(where, music_id, 1)
            result = {"lyrics": words, "style": plan["prompt"], "key": plan["key"],
                      "engine": "diffsynth", "model": band.MODEL, "tuning": p["tuning"],
                      "off_by_cents": heard.get("error_cents"),
                      "tuning_cents": heard.get("tuning_cents"), "why": plan["why"], "plan": plan,
                      "takes": takes, "take": 1, "voice_db": 0.0, "band_db": 0.0, "mix": 1}
            if plan["steady"]:
                result["bpm"] = plan["bpm"]
    except Exception:
        if not more:
            shutil.rmtree(where, ignore_errors=True)   # a retry starts clean, a failure leaves nothing
        raise
    finally:
        if listening:
            listening.cancel()
        for name in ("voice.wav", "context.wav"):
            (where / name).unlink(missing_ok=True)

    p.pop("more", None)
    db.run("UPDATE music SET status='succeeded', path=?, duration_s=?, result_meta=?, params=?, "
           "error=NULL, message=NULL, updated_at=? WHERE id=?",
           (str(path), await music._probe_seconds(path), json.dumps(result), json.dumps(p),
            db.now(), music_id))
    src.unlink(missing_ok=True)


def _key(asked: str, heard: str) -> str:
    """The person's own key when the band can take it as written ("D minor", "Bb major")."""
    note, _, mode = asked.strip().partition(" ")
    note = note[:1].upper() + note[1:].lower()
    mode = (mode or "major").strip().lower()
    ok = note and note[0] in "ABCDEFG" and note[1:] in ("", "#", "b") and mode in ("major", "minor")
    return f"{note} {mode}" if ok else heard


# --------------------------------------------------------------------------- after it is made

_mixing: dict[str, asyncio.Lock] = {}


def more(user: auth.User, music_id: str) -> None:
    """Three more takes of a finished song, back in the GPU queue. The song stays playable."""
    from app import music
    row = music.owned(user, music_id)
    m = music.meta(row)
    if row["task"] != TASK or row["status"] != "succeeded" or not m.get("takes") \
            or not folder(row).is_dir():
        raise HTTPException(400, "only a finished song in your own voice, made since 27 December "
                                 "2026, can have more takes")
    if not auth.is_unlimited(user.id) and len(m["takes"]) + TAKES > MAX_TAKES:
        raise HTTPException(400, f"this song already has {len(m['takes'])} takes")
    if music.rate_limited(user.id):
        raise HTTPException(429, f"you have made {cfg.USER_MUSIC_PER_HOUR} songs in the last "
                                 "hour, which is the limit for this account")
    p = json.loads(row["params"]) | {"more": True}
    # created_at is its place in the queue, and how long it may wait there.
    db.run("UPDATE music SET status='queued', message='queued', error=NULL, attempts=0, params=?, "
           "created_at=?, updated_at=? WHERE id=? AND status='succeeded'",
           (json.dumps(p), db.now(), db.now(), music_id))
    gpuqueue.kick()


def keep_song(music_id: str, error: str) -> bool:
    """More takes failed: the song itself is still there, so it does not turn into a failure."""
    row = db.one("SELECT * FROM music WHERE id=?", (music_id,))
    p = json.loads(row["params"] or "{}") if row else {}
    if not p.pop("more", None) or not row["path"] or not Path(row["path"]).exists():
        return False
    from app import music
    m = music.meta(row) | {"note": f"More takes could not be made: {error}"}
    db.run("UPDATE music SET status='succeeded', params=?, result_meta=?, message=NULL, error=NULL, "
           "updated_at=? WHERE id=?", (json.dumps(p), json.dumps(m), db.now(), music_id))
    return True


async def remix(user: auth.User, music_id: str, voice_db, levels: dict, band_db=None,
                take=None) -> dict:
    """New levels from the kept parts, and which take is the song. `levels` is for songs with
    instrument stems: {instrument: dB, or null to mute it}."""
    from app import music
    row = music.owned(user, music_id)
    if row["task"] != TASK or row["status"] != "succeeded" or not folder(row).is_dir():
        raise HTTPException(400, "only a finished song in your own voice can be remixed")

    def db_of(v, name):
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise HTTPException(400, f"the level of {name} must be a number")
        if not MIN_DB <= v <= MAX_DB:             # also false for nan
            raise HTTPException(400, f"levels go from {MIN_DB:g} to {MAX_DB:g} dB")
        return v

    if not isinstance(levels, dict):
        raise HTTPException(400, "levels must be {instrument: dB}")
    lock = _mixing.setdefault(music_id, asyncio.Lock())
    async with lock:
        m = music.meta(music.owned(user, music_id))
        whole = bool(m.get("takes"))
        if take is not None:
            if not whole or take not in [t["n"] for t in m["takes"]]:
                raise HTTPException(400, "no such take")
            m["take"] = take
            m.pop("note", None)
        if band_db is not None and whole:
            m["band_db"] = db_of(band_db, "the band")
        for b in m.get("band") or []:
            if b["key"] in levels:
                v = levels[b["key"]]
                b["muted"] = v is None
                if v is not None:
                    b["db"] = db_of(v, b["label"])
        if voice_db is not None:
            m["voice_db"] = db_of(voice_db, "your voice")
        try:
            if whole:
                await _mix_take(music_id, folder(row), m["take"], m["voice_db"], m["band_db"])
                _use(folder(row), music_id, m["take"])
            else:
                await _mix_stems(music_id, folder(row), m["band"], m["voice_db"])
        except gpuqueue.Busy:
            raise HTTPException(503, "the mixer is restarting; try again in a moment")
        except RuntimeError as exc:
            raise HTTPException(502, str(exc))
        m["mix"] = m.get("mix", 1) + 1
        db.run("UPDATE music SET result_meta=?, duration_s=?, updated_at=? WHERE id=?",
               (json.dumps(m), await music._probe_seconds(Path(row["path"])), db.now(), music_id))
    return m


def stem(user: auth.User, music_id: str, name: str) -> Path:
    from app import music
    row = music.owned(user, music_id)
    if name.startswith("take") and name[4:].isdigit():
        path = folder(row) / f"{name}.mp3"
    elif name in ("original", "voice") or name in INSTRUMENTS:
        path = folder(row) / f"{name}.flac"
    else:
        raise HTTPException(404, "no such part")
    if not path.exists():
        raise HTTPException(404, "no such part")
    return path
