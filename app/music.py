"""Songs made on the GPU with ACE-Step 1.5, through the studio's own `music` container.

What a person can ask for (`task`):
- describe  -- one sentence; the 4B composer model writes the lyrics, style and
               structure itself ("an upbeat Hindi wedding song about the monsoon").
- custom    -- their own lyrics (with [Verse]/[Chorus] tags) plus a style, or
               instrumental. An optional reference track steers the sound.
- cover     -- re-perform a source track in a new style, optionally with new
               lyrics; `strength` says how closely to follow the source.
- repaint   -- regenerate one stretch (start..end seconds) of a source track.
- extract   -- pull one stem (vocals, drums, ...) out of a source track.
- add_layer -- generate a new stem (e.g. strings) that fits a source track.
- extend    -- make a track longer: a repaint whose window runs past its end.
- accompany -- build the named instruments around a single track (upstream
               "complete"; it never changes the length).
- my_voice  -- the person's own singing, gently tuned, with a band (app/sing.py).

describe/custom/cover/repaint/extend run on XL turbo (8 steps, the fast
high-quality model); extract/add_layer/accompany exist only on XL base, which
the container also holds. The source or reference audio waits on disk while
the job queues.

How the source tasks must be configured (each line was a garbage-output cause):
- Caption and lyrics reach the DiT only from us; the LM is skipped for these
  tasks. Empty lyrics on a sung source give mumbling, so a studio song's own
  lyrics are reused and an upload's are transcribed (CPU Whisper).
- audio_cover_strength is the fraction of steps that see the source; below 1
  the rest run as plain text-to-music. So it is 1.0 except on cover.
- Repaint needs chunk_mask_mode=explicit, or the whole song is regenerated.
- track_classes must arrive as a list (repeated form keys), not a JSON string.
- The engine silently answers with turbo if XL base is not loaded; run()
  refuses a result from a model other than the one asked for.

Requests are queued by `app.gpuqueue`, which starts them only when WIS is idle
and enough VRAM is free; an out-of-memory answer puts the job back.
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import os
from pathlib import Path

import httpx
from fastapi import HTTPException

from app import auth, db, gpuqueue, service, sing
from app.config import cfg

log = __import__("logging").getLogger("studio.music")

TERMINAL = {"succeeded", "failed"}
TASKS = {
    "describe": "Describe it — the studio writes checked lyrics and the style",
    "custom": "Your lyrics and style (or instrumental)",
    "cover": "Cover a track in a new style",
    "repaint": "Redo one section of a track",
    "extract": "Pull out one stem",
    "add_layer": "Add a new instrument layer",
    "extend": "Make a track longer",
    "accompany": "Build a band around a single track",
    "my_voice": "Your own voice, tuned, with a band",
}
SOURCE_TASKS = {"cover", "repaint", "extract", "add_layer", "extend", "accompany",
                "my_voice"}
BASE_TASKS = {"extract": "extract", "add_layer": "lego", "accompany": "complete"}
# Sources whose words matter; for these an upload with no lyrics is transcribed.
SUNG_TASKS = {"cover", "repaint", "extend"}
VOCAL_TRACKS = {"vocals", "backing_vocals"}
TRACKS = ["vocals", "backing_vocals", "drums", "bass", "guitar", "keyboard", "strings",
          "synth", "percussion", "brass", "woodwinds", "fx"]
# 2026-12-12, the owner ("add it"): extract track "instrumental" = everything but the voices, the
# song without its singer (karaoke). ACE-Step can only pull ONE stem out, so this runs the voice
# service's UVR MDX-NET separator (the one resing uses), which is made for it.
INSTRUMENTAL = "instrumental"
LANGUAGES = {"en": "English", "hi": "Hindi", "zh": "Chinese", "ja": "Japanese",
             "ko": "Korean", "es": "Spanish", "fr": "French", "de": "German",
             "pt": "Portuguese", "it": "Italian", "ru": "Russian", "ar": "Arabic",
             "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "mr": "Marathi",
             "pa": "Punjabi", "ur": "Urdu", "sa": "Sanskrit", "unknown": "Auto"}
TURBO = "acestep-v15-xl-turbo"
# 2026-12-13, the owner: ACE Music V1 Flash as an OPTIONAL model ("leave the existing as default
# and flash as optional"). Measured on our 4090 (~/acemusic-eval): about twice as fast, better
# instrumentals and clearer English lyrics, but Hindi sung as gibberish (Whisper CER 0.91 vs
# ACE-Step 0.43), and it only makes new songs. So a "flash" request is made with ACE-Step instead
# -- with a note saying so -- for the edit tasks, a style-reference track, Hindi, the languages
# Flash does not list, and lyrics written in those scripts.
MODELS = {"ace-step": "ACE-Step 1.5 (default)",
          "flash": "⚡ ACE Music Flash (faster)"}
DEFAULT_MODEL = "ace-step"
FLASH_MODEL = "ace-music-v1-flash"
FLASH_LANGUAGES = {"en", "zh", "ja", "ko", "es", "fr", "de", "pt", "it", "ru", "unknown"}
# Arabic/Urdu, the Indic scripts (Devanagari .. Sinhala) and Myanmar.
_NOT_FLASH_SCRIPT = re.compile("[\u0600-\u06ff\u0900-\u0dff\u1000-\u109f]")
FLASH_NEED_MB = 18500          # measured 16.5 GB held while it runs
BASE = "acestep-v15-xl-base"
MAX_LYRICS = 4000
MAX_PROMPT = 1000
MIN_S, MAX_S = 10, 360
MIN_ADD_S, MAX_ADD_S = 10, 120
MIN_REPAINT_S, MAX_REPAINT_S = 3, 90
JOB_TIMEOUT_S = 20 * 60


def _input_path(music_id: str, which: str) -> Path:
    return cfg.music_dir / "inputs" / f"{music_id}-{which}.wav"


# --------------------------------------------------------------------------- reads

def owned(user: auth.User, music_id: str):
    row = db.one("SELECT * FROM music WHERE id=?", (str(music_id or ""),))
    if row is None or (row["user_id"] != user.id and not user.is_admin):
        raise HTTPException(404, "no such song")
    return row


def rate_limited(user_id: str) -> bool:
    if auth.is_unlimited(user_id):
        return False
    row = db.one("SELECT COUNT(*) AS n FROM music WHERE user_id=? AND created_at > ? "
                 "AND status != 'failed'", (user_id, db.now() - 3600))
    return bool(row and row["n"] >= cfg.USER_MUSIC_PER_HOUR)


def source_meta(user: auth.User, music_id: str | None) -> dict:
    """What the studio stored about a song it made: its style and lyrics."""
    if not music_id:
        return {}
    return meta(owned(user, music_id))


def source_from_music(user: auth.User, music_id: str, task: str | None = None) -> bytes:
    row = owned(user, music_id)
    recording = sing.folder(row) / "original.flac"
    if task == sing.TASK and recording.exists():
        return recording.read_bytes()          # another band for the same recording
    if row["status"] != "succeeded" or not row["path"] or not Path(row["path"]).exists():
        raise HTTPException(400, f"song {row['id']} is not finished ({row['status']})")
    return Path(row["path"]).read_bytes()


async def health() -> dict:
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(f"{cfg.MUSIC_URL}/health")
        resp.raise_for_status()
        return resp.json().get("data") or {}


def meta(row) -> dict:
    try:
        return json.loads(row["result_meta"] or "{}")
    except ValueError:
        return {}


# --------------------------------------------------------------------------- audio

async def _to_wav(raw: bytes, label: str, limit_s: int = MAX_S) -> bytes:
    """Any audio (mp3, m4a, wav, video soundtrack…) -> stereo 48 kHz wav."""
    from app.speech import _ffmpeg
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in", Path(tmp) / "out.wav"
        src.write_bytes(raw)
        try:
            await _ffmpeg(["-i", str(src), "-vn", "-t", str(limit_s), "-ac", "2", "-ar", "48000",
                           str(dst)])
        except RuntimeError:
            raise HTTPException(400, f"the {label} is not readable audio")
        return dst.read_bytes()


def _wav_seconds(wav: bytes) -> float:
    import io
    import wave
    with wave.open(io.BytesIO(wav)) as w:
        return w.getnframes() / float(w.getframerate())


async def transcribe_source(wav: bytes) -> str:
    """The sung words of a track, one line per phrase (CPU Whisper in the tts service)."""
    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            resp = await client.post(f"{cfg.TTS_URL}/transcribe_song",
                                     files={"audio": ("track.wav", wav, "audio/wav")})
    except httpx.HTTPError as exc:
        raise HTTPException(502, "could not read the lyrics from the track (the speech "
                                 f"service is unreachable: {type(exc).__name__}); type them in")
    if resp.status_code != 200:
        raise HTTPException(400, "could not read the lyrics from the track; type them in")
    return (resp.json().get("text") or "").strip()


# --------------------------------------------------------------------------- writes

def _num(value, name: str, lo: float, hi: float, integer: bool = False):
    if value in (None, ""):
        return None
    try:
        v = int(value) if integer else float(value)
    except (TypeError, ValueError):
        raise HTTPException(400, f"{name} must be a number")
    if not lo <= v <= hi:
        raise HTTPException(400, f"{name} must be between {lo:g} and {hi:g}")
    return v


async def create(user: auth.User, *, task: str = "custom", description: str = "",
                 style: str = "", lyrics: str = "", instrumental: bool = False,
                 language: str | None = None, duration=None, bpm=None, key: str = "",
                 time_signature: str = "", seed=None, strength=None, start=None, end=None,
                 track: str = "", instruments: list[str] | None = None,
                 add_seconds=None, title: str = "", source: bytes | None = None,
                 source_music_id: str | None = None,
                 reference: bytes | None = None, model: str | None = None,
                 tuning: str | None = None, band_style: str | None = None) -> str:
    task = (task or "custom").strip()
    model = model_name(model)
    if task not in TASKS:
        raise HTTPException(400, f"task must be one of {', '.join(TASKS)}")
    description, style, lyrics = (description or "").strip(), (style or "").strip(), \
        (lyrics or "").strip()
    if len(style) > MAX_PROMPT or len(description) > MAX_PROMPT:
        raise HTTPException(400, f"the style/description is over {MAX_PROMPT} characters")
    if len(lyrics) > MAX_LYRICS:
        raise HTTPException(400, f"the lyrics are over {MAX_LYRICS} characters")
    if task == "describe" and not description:
        raise HTTPException(400, "describe the song you want — e.g. \"a gentle lullaby in "
                                 "Hindi with soft piano\"")
    if task == "custom" and not (style or lyrics or instrumental):
        raise HTTPException(400, "give a style, lyrics, or both (or ask for an instrumental)")
    if task == sing.TASK and source is None:
        raise HTTPException(400, "record yourself singing, or give a recording of it (source_*)")
    if task in SOURCE_TASKS and source is None:
        raise HTTPException(400, f"{task} works on an existing track — give a source song")
    if task not in SOURCE_TASKS and source is not None:
        # 2026-12-12: say what to change (the Batiyao app feeds this back to correct its call).
        raise HTTPException(400, (
            f"task {task} makes a new song and takes no source_* track: to re-sing or change that "
            "track set task to cover (or repaint, extract, add_layer, extend, accompany); to make "
            "a new song that sounds like it, send it as reference_base64 (or reference_file / "
            "reference_url) instead"))
    if task in ("extract", "add_layer") and track not in TRACKS and \
            not (task == "extract" and track == INSTRUMENTAL):
        raise HTTPException(400, f"choose a track: {', '.join(TRACKS)}"
                                 + (f", or {INSTRUMENTAL} (the song without its singer)"
                                    if task == "extract" else ""))
    if task == "cover" and not style:
        raise HTTPException(400, "describe the new sound for the cover, e.g. \"jazz, smoky "
                                 "female vocal, upright bass, brushed drums\"")
    if task == "add_layer" and not style:
        raise HTTPException(400, f"describe the new {track.replace('_', ' ')} part, e.g. "
                                 "\"warm legato strings following the chords\"")
    if task == "accompany" and not style:
        raise HTTPException(400, "describe the arrangement you want around the track")
    instruments, band = [i for i in (instruments or []) if i], []
    if task == sing.TASK:
        band, tuning, band_style = sing.check(instruments, tuning, band_style)
        instruments = []
    if any(i not in TRACKS for i in instruments):
        raise HTTPException(400, f"instruments must be from: {', '.join(TRACKS)}")
    if task == "accompany" and not instruments:
        raise HTTPException(400, "choose the instruments to add")
    language = language or "unknown"
    if language not in LANGUAGES:
        # Accept the language's name too ("Hindi").
        language = next((k for k, v in LANGUAGES.items()
                         if v.lower() == str(language).lower()), None)
        if language is None:
            raise HTTPException(400, f"language must be one of {', '.join(LANGUAGES)}")
    duration = _num(duration, "duration", MIN_S, MAX_S)
    bpm = _num(bpm, "bpm", 30, 300, integer=True)
    seed = _num(seed, "seed", 0, 2 ** 31 - 1, integer=True)
    strength = _num(strength, "strength", 0.0, 1.0)
    start, end = _num(start, "start", 0, MAX_S), _num(end, "end", 0, MAX_S)
    if task == "repaint":
        if start is None or end is None or end <= start:
            raise HTTPException(400, "repaint needs start and end seconds, end after start")
        if not MIN_REPAINT_S <= end - start <= MAX_REPAINT_S:
            raise HTTPException(400, f"repaint a stretch of {MIN_REPAINT_S}-{MAX_REPAINT_S} "
                                     "seconds; for longer changes use a cover")
    if task == "extend":
        add_seconds = _num(add_seconds, "add_seconds", MIN_ADD_S, MAX_ADD_S) or 30.0
    if rate_limited(user.id):
        raise HTTPException(429, f"you have made {cfg.USER_MUSIC_PER_HOUR} songs in the last "
                                 "hour, which is the limit for this account")
    lyrics_by = "person" if lyrics else ""
    src_wav = await _to_wav(source, "source track") if source is not None else None
    ref_wav = await _to_wav(reference, "reference track", 60) if reference is not None else None

    src_seconds = _wav_seconds(src_wav) if src_wav is not None else None
    if task == sing.TASK and not sing.MIN_S <= src_seconds <= sing.MAX_S + 0.5:
        raise HTTPException(400, f"sing for {sing.MIN_S} seconds to {sing.MAX_S // 60} minutes; "
                                 f"this recording is {src_seconds:.0f} s")
    if task == "repaint" and end > src_seconds + 0.5:
        raise HTTPException(400, f"the track is only {src_seconds:.0f} s long; to add to its "
                                 "end, use extend")
    if task == "extend" and src_seconds + add_seconds > MAX_S:
        raise HTTPException(400, f"the result would be over {MAX_S} s")
    src = source_meta(user, source_music_id) if src_wav is not None else {}
    src_style, src_lyrics = (src.get("style") or "").strip(), (src.get("lyrics") or "").strip()
    if (task in SUNG_TASKS and src_wav is not None and not src_lyrics and not lyrics
            and not instrumental):
        # An upload: the model only knows the words we give it.
        src_lyrics = await transcribe_source(src_wav) or "[Instrumental]"
    if task in ("repaint", "extend") and not (style or src_style):
        raise HTTPException(400, "describe the music (genre, instruments, voice) so the new "
                                 "part matches")

    music_id = db.new_id("mus")
    for which, data in (("src", src_wav), ("ref", ref_wav)):
        if data is not None:
            _input_path(music_id, which).parent.mkdir(parents=True, exist_ok=True)
            _input_path(music_id, which).write_bytes(data)
    params = {"description": description, "style": style, "lyrics": lyrics,
              "instrumental": bool(instrumental), "language": language, "duration": duration,
              "bpm": bpm, "key": (key or "").strip()[:20],
              "time_signature": (time_signature or "").strip()[:4], "seed": seed,
              "strength": strength, "start": start, "end": end, "track": track,
              "instruments": instruments, "add_seconds": add_seconds,
              "src_seconds": src_seconds, "src_style": src_style, "src_lyrics": src_lyrics,
              "has_source": src_wav is not None, "has_reference": ref_wav is not None,
              "lyrics_by": lyrics_by, "model": model}
    if task == sing.TASK:
        params.update(band=band, tuning=tuning, band_style=band_style)
    title = (title or "").strip()[:120] or (description or style or lyrics.split("\n")[0]
                                           or TASKS[task])[:80]
    db.run("INSERT INTO music (id,user_id,task,title,params,status,message,created_at,"
           "updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
           (music_id, user.id, task, title, json.dumps(params), "queued", "queued",
            db.now(), db.now()))
    gpuqueue.kick()
    return music_id


def model_name(value) -> str:
    """"ace-step" (the default) or "flash", from what a person or an agent typed."""
    v = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    if v in ("", "default", "ace-step", "acestep", "ace-step-1.5", "ace-step-1-5", "ace"):
        return DEFAULT_MODEL
    if "flash" in v:
        return "flash"
    raise HTTPException(400, f"model must be one of: {', '.join(MODELS)} (ace-step is the default)")


def flash_refusal(task: str, p: dict) -> str | None:
    """Why a song asked of Flash is made with ACE-Step instead, or None when Flash can make it."""
    if task not in ("custom", "describe"):
        return "Flash only makes new songs, so this was made with ACE-Step."
    if p.get("has_reference"):
        return "Flash cannot follow a style-reference track, so this was made with ACE-Step."
    lang = p.get("language") or "unknown"
    if lang not in FLASH_LANGUAGES:
        return (f"Flash cannot sing {LANGUAGES.get(lang, lang)} well, so this was made with "
                "ACE-Step.")
    if not p.get("instrumental") and _NOT_FLASH_SCRIPT.search(p.get("lyrics") or ""):
        return "Flash cannot sing lyrics in this script well, so this was made with ACE-Step."
    return None


def wants_flash(row) -> bool:
    """For the GPU queue: this job will most likely run on Flash (it needs more free memory)."""
    try:
        p = json.loads(row["params"] or "{}")
    except (ValueError, TypeError):
        return False
    return p.get("model") == "flash" and row["task"] in ("custom", "describe") and \
        flash_refusal(row["task"], {**p, "language": p.get("language") or "unknown"}) is None


def _model(task: str) -> str:
    return BASE if task in BASE_TASKS else TURBO


def _form(task: str, p: dict) -> dict:
    """The ACE-Step /release_task fields for one job."""
    if task in SOURCE_TASKS:
        return _source_form(task, p)
    form = {"audio_format": "mp3", "batch_size": "1", "vocal_language": p["language"],
            "thinking": "true", "model": TURBO}
    if task == "describe":
        query = p["description"] + (" (instrumental, no vocals)" if p["instrumental"] else "")
        form.update(sample_mode="true", sample_query=query)
    else:
        form["prompt"] = p["style"]
        lyrics = "[Instrumental]" if p["instrumental"] else p["lyrics"]
        if lyrics:
            form["lyrics"] = lyrics
    for ours, theirs in (("duration", "audio_duration"), ("bpm", "bpm"), ("key", "key_scale"),
                         ("time_signature", "time_signature")):
        if p.get(ours) not in (None, ""):
            form[theirs] = str(p[ours])
    if p["seed"] is not None:
        form.update(use_random_seed="false", seed=str(p["seed"]))
    return form


def _source_form(task: str, p: dict) -> dict:
    """A job that works on a source track. Settings follow upstream's own UI per task
    (acestep/ui/gradio/events/generation/*); see the module docstring for why."""
    form = {"audio_format": "mp3", "batch_size": "1", "model": _model(task),
            "vocal_language": p["language"], "thinking": "false", "use_cot_caption": "false",
            "use_cot_language": "false", "shift": "3.0",
            "audio_cover_strength": "1.0", "cover_noise_strength": "0.0"}
    if task in BASE_TASKS:
        # DCW is left unset: the API does not read it from a form, and the
        # engine already turns it off for base (it garbles non-turbo output).
        form.update(task_type=BASE_TASKS[task], inference_steps="50", guidance_scale="7.0")
    else:
        form["inference_steps"] = "8"
    style = p["style"] or p.get("src_style", "")
    own = "[Instrumental]" if p["instrumental"] else p["lyrics"]
    src_lyrics = p.get("src_lyrics", "")
    if task == "cover":
        form.update(task_type="cover", prompt=p["style"], lyrics=own or src_lyrics,
                    audio_cover_strength=str(0.5 if p["strength"] is None else p["strength"]))
    elif task == "repaint":
        form.update(task_type="repaint", prompt=style, lyrics=own or src_lyrics,
                    repainting_start=str(p["start"]), repainting_end=str(p["end"]),
                    chunk_mask_mode="explicit", repaint_mode="balanced")
    elif task == "extend":
        lyrics = src_lyrics if not p["lyrics"] else f"{src_lyrics}\n\n{p['lyrics']}".strip()
        if p["instrumental"]:
            lyrics = "[Instrumental]"
        src_s = p["src_seconds"]
        form.update(task_type="repaint", prompt=style, lyrics=lyrics,
                    repainting_start=f"{src_s:.2f}",
                    repainting_end=f"{src_s + p['add_seconds']:.2f}",
                    chunk_mask_mode="explicit", repaint_mode="balanced")
    elif task == "extract":
        # Upstream fills the caption with the bare track name and blanks the lyrics.
        form.update(prompt=p["track"], lyrics="", track_name=p["track"],
                    vocal_language="unknown")
    elif task == "add_layer":
        sung = p["track"] in VOCAL_TRACKS and p["lyrics"]
        form.update(prompt=p["style"], lyrics=p["lyrics"] if sung else "[Instrumental]",
                    track_name=p["track"])
        if not sung:
            form["vocal_language"] = "unknown"
    elif task == "accompany":
        # A list: httpx sends repeated keys, which the engine reads as one list.
        form.update(prompt=p["style"], lyrics=own or src_lyrics,
                    track_classes=list(p["instruments"]))
    for ours, theirs in (("bpm", "bpm"), ("key", "key_scale"),
                         ("time_signature", "time_signature")):
        if p.get(ours) not in (None, ""):
            form[theirs] = str(p[ours])
    if p["seed"] is not None:
        form.update(use_random_seed="false", seed=str(p["seed"]))
    return form


async def _compose_first(client: httpx.AsyncClient, p: dict, form: dict) -> dict:
    query = p["description"]
    if p.get("duration"):
        query += f" (about {int(p['duration'])} seconds long)"
    resp = await client.post(f"{cfg.MUSIC_URL}/v1/create_sample", json={
        "query": query, "instrumental": bool(p["instrumental"]),
        "vocal_language": p["language"]}, timeout=300.0)
    body = resp.json()
    if resp.status_code != 200 or body.get("code") != 200:
        detail = str(body.get("error") or body.get("detail") or resp.status_code)
        if _oom(detail):
            raise gpuqueue.Busy()
        raise RuntimeError(f"writing the song failed: {detail[:300]}")
    song = body["data"]
    form = {k: v for k, v in form.items() if k not in ("sample_mode", "sample_query")}
    form["prompt"] = song.get("caption") or p["description"]
    form["lyrics"] = "[Instrumental]" if p["instrumental"] else (song.get("lyrics") or "")
    if song.get("vocal_language") and p["language"] == "unknown":
        form["vocal_language"] = song["vocal_language"]
    for ours, theirs, composed in (("bpm", "bpm", "bpm"), ("key", "key_scale", "keyscale"),
                                   ("time_signature", "time_signature", "timesignature")):
        if p.get(ours) in (None, "") and song.get(composed):
            form[theirs] = str(song[composed])
    return form


def _oom(text: str) -> bool:
    t = (text or "").lower()
    return ("out of memory" in t or "cuda oom" in t or "outofmemory" in t
            or "no available memory for the cache blocks" in t or "insufficient memory" in t)


async def _run_instrumental(row, p: dict) -> None:
    """The source song without its singer, from the voice service's vocal separator."""
    from app import voices
    music_id = row["id"]
    db.run("UPDATE music SET message=?, updated_at=? WHERE id=?",
           ("separating the singer from the music", db.now(), music_id))
    job = "sep_" + music_id.split("_", 1)[-1]          # the voice service wants abc_<alnum>
    await voices._rvc("POST", "/separate", data={"job": job}, timeout=1800.0,
                      files={"file": ("song.wav", _input_path(music_id, "src").read_bytes(),
                                      "audio/wav")})
    work = cfg.music_dir / row["user_id"] / f"{music_id}.sep"
    got = await voices._rvc_fetch(job, ["music.wav"], work)
    if "music.wav" not in got:
        raise RuntimeError("the vocal separator gave no music track")
    dest = cfg.music_dir / row["user_id"]
    path, part = dest / f"{music_id}.mp3", dest / f"{music_id}.part.mp3"
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-v", "error", "-y", "-i", str(work / "music.wav"), "-codec:a", "libmp3lame",
        "-q:a", "2", str(part), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    _, err = await proc.communicate()
    shutil.rmtree(work, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(f"could not encode the music track: {err.decode()[-200:]}")
    os.replace(part, path)
    duration = await _probe_seconds(path)
    result = {"lyrics": "", "style": "the song without its singer", "track": INSTRUMENTAL,
              "duration_s": duration, "model": "UVR-MDX-NET-Voc_FT (vocal separator)"}
    db.run("UPDATE music SET status='succeeded', path=?, duration_s=?, result_meta=?, "
           "message=NULL, updated_at=? WHERE id=?",
           (str(path), duration, json.dumps(result), db.now(), music_id))
    for which in ("src", "ref"):
        _input_path(music_id, which).unlink(missing_ok=True)


async def _flash_stop() -> None:
    """Shut the Flash engine down and wait until it has gone, so the card is free again."""
    try:
        async with httpx.AsyncClient(timeout=150.0) as client:
            await client.post(f"{cfg.MUSIC_FLASH_URL}/stop")
    except httpx.HTTPError as exc:
        log.warning("could not stop the Flash engine (%s); its idle timer will", exc)


async def _flash_plan(client: httpx.AsyncClient, sid: str) -> dict:
    """The plan Flash wrote (bpm, keyscale, timesignature, duration, language), from its events."""
    since = 0
    for _ in range(8):
        r = await client.get(f"{cfg.MUSIC_FLASH_URL}/api/sessions/{sid}/events",
                             params={"since": since})
        if r.status_code != 200:
            break
        events = r.json().get("events") or []
        for e in events:
            if e.get("event") == "metadata":
                return e.get("metadata") or {}
        if len(events) < 256:
            break
        since += len(events)
    return {}


async def _run_flash(row, p: dict, task: str) -> None:
    """One new song on ACE Music V1 Flash: start the engine, make it, always stop the engine."""
    music_id = row["id"]
    instrumental = bool(p.get("instrumental"))
    style = (p.get("style") or "").strip()
    caption = ", ".join(x for x in ((p.get("description") or "").strip() if task == "describe"
                                    or not style else "", style) if x)
    if instrumental and "instrumental" not in caption.lower():
        caption = (caption + ", " if caption else "") + "instrumental, no vocals"
    caption = caption or "a song with a clear lead vocal, arranged to suit the lyrics"
    lyrics = "" if instrumental else (p.get("lyrics") or "").strip()
    body = {"caption": caption[:MAX_PROMPT], "lyrics": lyrics, "max_duration": MAX_S}
    if p.get("duration"):
        body["duration"] = float(p["duration"])
    if p.get("seed") is not None:
        body["seed"] = int(p["seed"])
    if p.get("bpm"):
        body["bpm"] = int(p["bpm"])
    if p.get("key"):
        body["keyscale"] = p["key"]
    if p.get("time_signature"):
        body["timesignature"] = int(p["time_signature"])
    db.run("UPDATE music SET message=?, updated_at=? WHERE id=?",
           ("starting the Flash engine", db.now(), music_id))
    from app import lyricist
    await lyricist.free_card()          # qwen4 must be off the card: Flash holds ~16.5 GB
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                r = await client.post(f"{cfg.MUSIC_FLASH_URL}/start", timeout=600.0)
            except httpx.HTTPError as exc:
                raise RuntimeError(f"the Flash music engine is unreachable ({type(exc).__name__})")
            if r.status_code != 200:
                detail = ""
                try:
                    detail = str(r.json().get("error") or "")
                except ValueError:
                    detail = r.text
                if _oom(detail):
                    raise gpuqueue.Busy()
                raise RuntimeError(f"the Flash engine did not start: {detail[:300]}")
            db.run("UPDATE music SET message=?, updated_at=? WHERE id=?",
                   ("generating with Flash", db.now(), music_id))
            r = await client.post(f"{cfg.MUSIC_FLASH_URL}/api/sessions", json=body)
            if r.status_code >= 400:
                raise RuntimeError(f"Flash refused the song: {r.text[:300]}")
            sid = r.json()["id"]
            loop = asyncio.get_running_loop()
            deadline = loop.time() + JOB_TIMEOUT_S
            while True:
                await asyncio.sleep(2)
                s = (await client.get(f"{cfg.MUSIC_FLASH_URL}/api/sessions/{sid}")).json()
                status = s.get("status")
                if status == "complete":
                    break
                if status in ("failed", "stopped"):
                    ev = (await client.get(f"{cfg.MUSIC_FLASH_URL}/api/sessions/{sid}/events",
                                           params={"since": 0})).json().get("events") or []
                    msg = next((e.get("message") for e in reversed(ev)
                                if e.get("event") == "error"), "") or status
                    if _oom(msg):
                        raise gpuqueue.Busy()
                    raise RuntimeError(f"the song failed: {msg[:300]}")
                if loop.time() > deadline:
                    raise RuntimeError(f"the song took longer than {JOB_TIMEOUT_S // 60} minutes")
            audio = await client.get(f"{cfg.MUSIC_FLASH_URL}/api/sessions/{sid}/mp3",
                                     timeout=300.0)
            audio.raise_for_status()
            plan = await _flash_plan(client, sid)
            seed = (s.get("options") or {}).get("seed")
            try:      # Flash keeps a library of its own; the studio's copy is the one that counts
                await client.post(f"{cfg.MUSIC_FLASH_URL}/api/library",
                                  json={"action": "delete_song", "id": sid})
            except httpx.HTTPError:
                pass
    finally:
        await _flash_stop()
    dest = cfg.music_dir / row["user_id"]
    dest.mkdir(parents=True, exist_ok=True)
    path, part = dest / f"{music_id}.mp3", dest / f"{music_id}.part"
    part.write_bytes(audio.content)
    os.replace(part, path)
    result = {"lyrics": lyrics, "style": caption[:MAX_PROMPT], "bpm": plan.get("bpm"),
              "key": plan.get("keyscale"), "time_signature": plan.get("timesignature"),
              "duration_s": plan.get("duration"), "seed": seed, "model": FLASH_MODEL,
              "engine": "flash"}
    duration = await _probe_seconds(path)
    db.run("UPDATE music SET status='succeeded', path=?, duration_s=?, result_meta=?, "
           "message=NULL, updated_at=? WHERE id=?",
           (str(path), duration, json.dumps(result), db.now(), music_id))
    for which in ("src", "ref"):
        _input_path(music_id, which).unlink(missing_ok=True)


async def run(row) -> None:
    """Called by the GPU queue when the card is free. Raises gpuqueue.Busy on a full GPU."""
    music_id, task, p = row["id"], row["task"], json.loads(row["params"])
    if task == "extract" and p.get("track") == INSTRUMENTAL:
        await _run_instrumental(row, p)
        return
    if task == sing.TASK:
        await sing.run(row, p)
        return
    files = {}
    if p.get("has_source"):
        files["src_audio"] = ("source.wav", _input_path(music_id, "src").read_bytes(),
                              "audio/wav")
    if p.get("has_reference"):
        files["reference_audio"] = ("reference.wav", _input_path(music_id, "ref").read_bytes(),
                                    "audio/wav")
    if task == "describe" and not p["instrumental"] and not p.get("lyrics"):
        # 2026-12-12, the owner: the studio's own model writes the words and a second pass checks
        # them; ACE-Step's 4B composer wrote abusive Hindi lyrics about nothing that was asked.
        # Done here, in the job, so generate_music still returns at once.
        from app import lyricist
        db.run("UPDATE music SET message=?, updated_at=? WHERE id=?",
               ("writing the lyrics", db.now(), music_id))
        try:
            song = await lyricist.lyrics_for(p["description"], None if p["language"] == "unknown"
                                             else p["language"], p.get("duration"))
        except HTTPException as exc:
            raise RuntimeError(str(exc.detail))
        finally:
            await lyricist.free_card()
        p["lyrics"] = song["lyrics"].strip()[:MAX_LYRICS]
        p["style"] = p.get("style") or (song.get("style") or "").strip()[:MAX_PROMPT]
        if p["language"] == "unknown" and song.get("language") in LANGUAGES:
            p["language"] = song["language"]
        p["lyrics_by"] = "studio lyricist (checked)"
        task = "custom"
        # Kept, so a retry after a busy GPU sings the same checked words.
        db.run("UPDATE music SET task=?, params=?, message=?, updated_at=? WHERE id=?",
               (task, json.dumps(p), "queued", db.now(), music_id))
    if p.get("model") == "flash":
        why = flash_refusal(task, p)
        if why is None:
            await _run_flash(row, p, task)
            return
        p["model_note"] = why
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            form = _form(task, p)
            if task == "describe" and any(p.get(k) not in (None, "") for k in
                                          ("duration", "bpm", "key", "time_signature")):
                # In one-shot describe mode the composer's own length/tempo/key
                # overwrite the person's. So: let it write the song first, then
                # render that as a custom song with the person's settings.
                form = await _compose_first(client, p, form)
            resp = await client.post(f"{cfg.MUSIC_URL}/release_task", data=form,
                                     files=files or None)
            if resp.status_code == 429:
                raise gpuqueue.Busy()
            body = resp.json()
            if resp.status_code != 200 or body.get("code") != 200:
                raise RuntimeError(body.get("error") or body.get("detail")
                                   or f"the music service answered HTTP {resp.status_code}")
            task_id = body["data"]["task_id"]
            loop = asyncio.get_running_loop()
            deadline = loop.time() + JOB_TIMEOUT_S
            while True:
                await asyncio.sleep(3)
                q = (await client.post(f"{cfg.MUSIC_URL}/query_result",
                                       json={"task_id_list": [task_id]})).json()
                item = (q.get("data") or [{}])[0]
                if item.get("status") == 1:
                    break
                if item.get("status") == 2:
                    detail = str(item.get("result") or item.get("error") or "")
                    if _oom(detail):
                        raise gpuqueue.Busy()
                    raise RuntimeError(f"the song failed: {detail[:300] or 'unknown error'}")
                if loop.time() > deadline:
                    raise RuntimeError(f"the song took longer than {JOB_TIMEOUT_S // 60} minutes")
            results = json.loads(item["result"]) if isinstance(item["result"], str) \
                else item["result"]
            first = results[0]
            used = first.get("dit_model")
            if used and used != form["model"]:
                # The engine answers with its default model when the one asked for
                # is not loaded; turbo cannot do stem tasks and returns noise.
                raise RuntimeError(f"the music engine used {used} instead of {form['model']}; "
                                   "stem tasks need the base model, which is not loaded")
            audio = await client.get(f"{cfg.MUSIC_URL}{first['file']}")
            audio.raise_for_status()
    except (httpx.ConnectError, httpx.RemoteProtocolError):
        # The engine restarts itself after idling (see music/studio_entry.py);
        # a job that meets it mid-restart goes back in the queue.
        raise gpuqueue.Busy()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"the music service is unreachable ({type(exc).__name__})")

    dest = cfg.music_dir / row["user_id"]
    dest.mkdir(parents=True, exist_ok=True)
    path, part = dest / f"{music_id}.mp3", dest / f"{music_id}.part"
    part.write_bytes(audio.content)
    os.replace(part, path)
    metas = first.get("metas") or {}
    result = {"lyrics": first.get("lyrics") or "", "style": first.get("prompt") or "",
              "bpm": metas.get("bpm"), "key": metas.get("keyscale"),
              "time_signature": metas.get("timesignature"),
              "duration_s": metas.get("duration"), "seed": first.get("seed_value"),
              "model": first.get("dit_model"), "composer": first.get("lm_model"),
              "engine": "ace-step"}
    if p.get("model_note"):
        result["note"] = p["model_note"]
    duration = await _probe_seconds(path)
    db.run("UPDATE music SET status='succeeded', path=?, duration_s=?, result_meta=?, "
           "message=NULL, updated_at=? WHERE id=?",
           (str(path), duration, json.dumps(result), db.now(), music_id))
    for which in ("src", "ref"):
        _input_path(music_id, which).unlink(missing_ok=True)


async def _probe_seconds(path: Path) -> float | None:
    proc = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
        str(path), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    out, _ = await proc.communicate()
    try:
        return round(float(out.decode().strip()), 1)
    except ValueError:
        return None


async def wait(music_id: str, seconds: float, poll: float = 2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while True:
        row = db.one("SELECT * FROM music WHERE id=?", (music_id,))
        if row["status"] in TERMINAL or loop.time() + poll > deadline:
            return row
        await asyncio.sleep(poll)


def add_to_project(user: auth.User, music_id: str, project) -> int:
    row = owned(user, music_id)
    if row["status"] != "succeeded" or not row["path"] or not Path(row["path"]).exists():
        raise HTTPException(400, f"song {row['id']} is not finished ({row['status']}); call "
                                 "get_music until it has succeeded")
    return service.add_files(project, [(f"{row['id']}.mp3", "audio/mpeg",
                                        Path(row["path"]).read_bytes())])


def delete(user: auth.User, music_id: str) -> None:
    row = owned(user, music_id)
    if row["status"] == "generating":
        raise HTTPException(409, "this song is being generated; delete it once it finishes")
    _remove(row)


def _remove(row) -> None:
    for which in ("src", "ref"):
        _input_path(row["id"], which).unlink(missing_ok=True)
    if row["path"]:
        Path(row["path"]).unlink(missing_ok=True)
    shutil.rmtree(sing.folder(row), ignore_errors=True)
    db.run("DELETE FROM music WHERE id=?", (row["id"],))


def delete_for_user(user_id: str) -> None:
    for row in db.query("SELECT * FROM music WHERE user_id=?", (user_id,)):
        _remove(row)


def purge_older_than(cutoff: float) -> None:
    for row in db.query("SELECT * FROM music WHERE updated_at < ? AND status != 'generating'",
                        (cutoff,)):
        _remove(row)
