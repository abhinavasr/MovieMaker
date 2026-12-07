"""The person's own footage: upload videos and photos, let the studio watch them, cut them to music.

Asked for 2026-11-30: "add a capability of user to share X number of video and photos, and we
should be able to leverage the local AI to think on the clips (with duration) that will be best
from those videos to work for a video". Built on what Batiyao's BCut taught (signal processing
finds WHEN to cut, the model decides WHAT goes there, and the edit still happens without the
model), with this box's compute:

  upload (in pieces, up to 2 GB each)
    -> prepare   ffprobe, a 540p H.264 preview copy, a thumbnail                       CPU
    -> analyse   one ffmpeg pass: scene changes, sharpness, brightness, motion; loudness -> moments
    -> watch     the person's thinking model (27B or Flash-Next, their Settings choice) looks at
                 four time-stamped frames of each moment: what, who, shot size, quality,
                 interest, the best part                                               GPU turn
  make the cut
    -> music     their song, or ACE-Step writes one to fit; the speech service finds beats,
                 bar lines and sections                                                CPU
    -> plan      the thinking model assigns moments to the song's sections (text only)  GPU turn
    -> lay out   code snaps every cut to the beat grid and fits in/out inside each moment
    -> apply     shots of make "footage" / "photo" (opts: media, in, out, move) in one scene per
                 section; the song on the music lane
    -> conform   each shot becomes a clip at export size on the CPU (Ken Burns for photos), so
                 the editor, the stage and the export treat them like any other clip.

Research behind the choices (2026-11-30): CutClaw (arXiv 2603.29664) does the same split --
captions per shot, a planner per song section, cuts snapped to downbeats -- and beat dedicated
highlight detectors; all published systems plan from text descriptions, not by watching video.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import math
import random
import re
import shutil
import subprocess
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app import auth, cutkinds, db, geo, vtemplates
from app.config import cfg

log = logging.getLogger("studio.footage")
router = APIRouter()

MAX_FILE_BYTES = 2 * 1024 ** 3          # the person's choice: phone footage up to ~2 GB each
MAX_ITEMS = 80                          # videos + photos + songs per production
CHUNK_BYTES = 32 * 1024 ** 2            # Cloudflare refuses request bodies over 100 MB
MAX_CHUNK = 48 * 1024 ** 2
PROXY_SHORT = 540
SCENE_CUT = 10.0                        # scdet score: measured cuts 16-24, motion within a shot <= 7
MOMENT_MAX = 7.0                        # longer stretches are split into moments of ~4.5 s
MOMENT_MIN = 0.6
FOOTAGE_MAKES = ("footage", "photo")
PACES = {"calm": 8, "upbeat": 4, "energetic": 2}   # beats per cut
LENGTHS = (15, 30, 60)
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".3gp", ".mts", ".m2ts"}
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif", ".bmp", ".gif", ".tif",
             ".tiff"}
MUSIC_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
MOVES = ("in", "out", "left", "right", "still")

_cpu = asyncio.Semaphore(2)              # preparing/analysing at once
_conform_sem = asyncio.Semaphore(3)
_busy: set[str] = set()                  # media / shot ids being worked on
_tasks: set = set()


# =========================================================================== small helpers

def _jl(text, default):
    try:
        return json.loads(text) if text else default
    except ValueError:
        return default


def _dir(pid: str) -> Path:
    d = cfg.uploads_dir / pid / "media"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _kind_of(name: str, mime: str) -> str | None:
    ext = Path(name).suffix.lower()
    mime = (mime or "").lower()
    if ext in VIDEO_EXT or mime.startswith("video/"):
        return "video"
    if ext in PHOTO_EXT or mime.startswith("image/"):
        return "photo"
    if ext in MUSIC_EXT or mime.startswith("audio/"):
        return "music"
    return None


def _set(mid: str, **kw) -> None:
    kw["updated_at"] = db.now()
    cols = ", ".join(f"{k}=?" for k in kw)
    db.run(f"UPDATE prod_media SET {cols} WHERE id=?", (*kw.values(), mid))


def _media(pid: str, mid: str):
    row = db.one("SELECT * FROM prod_media WHERE id=? AND project_id=?", (mid, pid))
    if row is None:
        raise HTTPException(404, "no such file in this production")
    return row


def _run(cmd: list[str], timeout: int = 3600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def _spawn(coro) -> None:
    t = asyncio.create_task(coro)
    _tasks.add(t)
    t.add_done_callback(_tasks.discard)


def fmt_t(s: float) -> str:
    s = max(0.0, float(s))
    return f"{int(s // 60)}:{s % 60:04.1f}"


# =========================================================================== upload

def start_upload(pid: str, user: auth.User, name: str, size: int, mime: str) -> dict:
    name = Path(str(name or "file")).name[:160] or "file"
    kind = _kind_of(name, mime)
    if kind is None:
        raise HTTPException(415, f"{name}: only videos, photos and songs can be added here")
    try:
        size = int(size)
    except (TypeError, ValueError):
        raise HTTPException(400, "the file size is missing")
    if size <= 0:
        raise HTTPException(400, f"{name} is empty")
    if size > MAX_FILE_BYTES:
        raise HTTPException(413, f"{name} is {size / 1024 ** 3:.1f} GB; the limit is 2 GB per file. "
                                 "Trim it on the phone first, or export it at 1080p.")
    again = db.one("SELECT id, kind, received FROM prod_media WHERE project_id=? AND name=? AND size=? "
                   "AND status='uploading'", (pid, name, size))
    if again is not None:
        # The same file picked again after a reload or a lost connection: carry on from where
        # the studio got to, instead of sending it all again.
        return {"id": again["id"], "kind": again["kind"], "chunk": CHUNK_BYTES,
                "received": again["received"]}
    n = db.one("SELECT COUNT(*) AS n FROM prod_media WHERE project_id=?", (pid,))["n"]
    if n >= MAX_ITEMS:
        raise HTTPException(400, f"a production holds up to {MAX_ITEMS} files; remove some first")
    free = shutil.disk_usage(cfg.uploads_dir).free
    if free < size * 2 + 5 * 1024 ** 3:
        raise HTTPException(507, "the studio is short of disk space right now; try a smaller file")
    mid = db.new_id("med")
    ext = Path(name).suffix.lower()[:8] or {"video": ".mp4", "photo": ".jpg", "music": ".mp3"}[kind]
    path = _dir(pid) / f"{mid}{ext}"
    path.write_bytes(b"")
    idx = (db.one("SELECT MAX(idx) AS m FROM prod_media WHERE project_id=?", (pid,))["m"] or 0) + 1
    now = db.now()
    db.run("INSERT INTO prod_media (id, project_id, user_id, idx, kind, name, mime, size, received, "
           "path, status, message, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,0,?,?,?,?,?)",
           (mid, pid, user.id, idx, kind, name, (mime or "")[:80], size, str(path), "uploading",
            "Uploading", now, now))
    return {"id": mid, "kind": kind, "chunk": CHUNK_BYTES, "received": 0}


def add_bytes(pid: str, user: auth.User, name: str, mime: str, data: bytes) -> str:
    """A whole file in one go (an assistant handing over a public URL's download)."""
    st = start_upload(pid, user, name, len(data), mime)
    row = db.one("SELECT path FROM prod_media WHERE id=?", (st["id"],))
    Path(row["path"]).write_bytes(data)
    _set(st["id"], received=len(data), status="preparing", message="Waiting to be prepared")
    return st["id"]


async def put_chunk(pid: str, mid: str, offset: int, request: Request) -> dict:
    row = _media(pid, mid)
    if row["status"] != "uploading":
        return {"received": row["received"], "done": True}
    if offset != row["received"]:
        # The client resumes from what the studio has (a dropped connection, a retried chunk).
        raise HTTPException(409, json.dumps({"received": row["received"]}))
    got = 0
    with open(row["path"], "r+b") as f:
        f.seek(offset)
        async for part in request.stream():
            got += len(part)
            if got > MAX_CHUNK or offset + got > row["size"]:
                f.truncate(offset)
                raise HTTPException(413, "that piece is too large")
            f.write(part)
        f.truncate(offset + got)
    received = offset + got
    _set(mid, received=received, message=f"Uploading {received * 100 // max(1, row['size'])}%")
    return {"received": received, "done": received >= row["size"]}


def finish_upload(pid: str, mid: str) -> dict:
    row = _media(pid, mid)
    if row["status"] == "uploading":
        if row["received"] < row["size"]:
            raise HTTPException(409, json.dumps({"received": row["received"]}))
        _set(mid, status="preparing", message="Waiting to be prepared")
    return {"ok": True}


def delete_media(pid: str, mid: str) -> None:
    row = _media(pid, mid)
    for p in [row["path"], row["proxy"], row["thumb"]] + \
            [m.get("thumb") for m in _jl(row["analysis"], {}).get("moments") or []]:
        if p:
            Path(p).unlink(missing_ok=True)
    db.run("DELETE FROM prod_media WHERE id=?", (mid,))


# =========================================================================== prepare

def _probe(path: str) -> dict:
    out = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                path], 120)
    if out.returncode != 0:
        raise RuntimeError("the file could not be read as a video, photo or song")
    j = json.loads(out.stdout or b"{}")
    fmt = j.get("format") or {}
    v = next((s for s in j.get("streams") or [] if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), None)
    a = next((s for s in j.get("streams") or [] if s.get("codec_type") == "audio"), None)
    info = {"seconds": round(float(fmt.get("duration") or (v or {}).get("duration") or 0), 3),
            "audio": a is not None}
    if v:
        w, h = int(v.get("width") or 0), int(v.get("height") or 0)
        rot = 0
        for sd in v.get("side_data_list") or []:
            if "rotation" in sd:
                rot = int(float(sd["rotation"]))
        rot = rot or int(float((v.get("tags") or {}).get("rotate") or 0))
        if abs(rot) % 180 == 90:
            w, h = h, w
        num, _, den = str(v.get("avg_frame_rate") or "0/1").partition("/")
        try:
            fps = float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            fps = 0.0
        info.update(width=w, height=h, fps=round(fps, 2), codec=v.get("codec_name"),
                    hdr=v.get("color_transfer") in ("smpte2084", "arib-std-b67"))
    return info


def _tone(info: dict) -> str:
    """HDR phone video (HLG / PQ) to SDR, so it is not washed out next to everything else."""
    if info.get("hdr"):
        return ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
                "zscale=t=bt709:m=bt709:r=tv,format=yuv420p,")
    return ""


def _prepare_video(row) -> dict:
    info = _probe(row["path"])
    if not info.get("width") or info["seconds"] <= 0.3:
        raise RuntimeError("no picture in this video, or it is shorter than a third of a second")
    d = Path(row["path"]).parent
    proxy = d / f"{row['id']}_p.mp4"
    portrait = info["height"] >= info["width"]
    scale = f"scale={PROXY_SHORT}:-2" if portrait else f"scale=-2:{PROXY_SHORT}"
    fps = ",fps=30" if info.get("fps", 0) > 31 else ""
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", row["path"], "-vf",
           f"{_tone(info)}{scale}{fps},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "26", "-g", "15", "-movflags", "+faststart"]
    cmd += ["-c:a", "aac", "-b:a", "96k", "-ac", "2"] if info["audio"] else ["-an"]
    out = _run(cmd + [str(proxy)])
    if out.returncode != 0 and info.get("hdr"):
        # Tagged HDR without the colour details the tone-mapper needs (2026-12-01: six clips
        # failed with "Invalid argument"): made without tone-mapping, and the export follows.
        log.info("%s: HDR tone-mapping failed; using the picture as it is", row["name"])
        info["hdr"] = False
        info["hdr_skipped"] = True
        cmd = [x.replace(_tone({"hdr": True}), "") if isinstance(x, str) else x for x in cmd]
        out = _run(cmd + [str(proxy)])
    if out.returncode != 0:
        raise RuntimeError("could not make a preview copy: " +
                           out.stderr.decode(errors="replace")[-300:])
    thumb = d / f"{row['id']}_t.jpg"
    _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{min(1.0, info['seconds'] / 3):.2f}", "-i",
          str(proxy), "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", str(thumb)], 60)
    info.update(geo.read(row["path"], "video"))
    _set(row["id"], proxy=str(proxy), thumb=str(thumb) if thumb.exists() else None,
         info=json.dumps(info))
    return info


def _prepare_photo(row) -> dict:
    from PIL import Image, ImageOps
    d = Path(row["path"]).parent
    norm = d / f"{row['id']}_p.jpg"
    try:
        im = Image.open(row["path"])
        im = ImageOps.exif_transpose(im)
    except Exception:                                          # noqa: BLE001
        # HEIC and friends: ffmpeg reads more than PIL does here.
        tmp = d / f"{row['id']}_x.png"
        out = _run(["ffmpeg", "-y", "-v", "error", "-i", row["path"], "-frames:v", "1", str(tmp)], 120)
        if out.returncode != 0 or not tmp.exists():
            raise RuntimeError("this photo's format could not be read; send a JPEG or PNG")
        im = Image.open(tmp)
    im = im.convert("RGB")
    im.thumbnail((2560, 2560))
    im.save(norm, "JPEG", quality=90)
    t = im.copy()
    t.thumbnail((360, 360))
    thumb = d / f"{row['id']}_t.jpg"
    t.save(thumb, "JPEG", quality=80)
    (d / f"{row['id']}_x.png").unlink(missing_ok=True)
    info = {"width": im.width, "height": im.height, "seconds": 0, **geo.read(row["path"], "photo")}
    _set(row["id"], proxy=str(norm), thumb=str(thumb), info=json.dumps(info))
    return info


def _prepare_music(row) -> dict:
    info = _probe(row["path"])
    if not info.get("audio") or info["seconds"] < 3:
        raise RuntimeError("no sound in this file, or it is shorter than 3 seconds")
    _set(row["id"], info=json.dumps(info))
    return info


# =========================================================================== analyse (CPU)

def _signals(proxy: str) -> list[dict]:
    """Four frames a second: scene-change score, sharpness (blurdetect: higher = blurrier),
    brightness, saturation. One ffmpeg pass over the 540p copy: ~1.4 s for a 6-minute video."""
    tmp = Path(proxy).with_suffix(".sig.txt")
    out = _run(["ffmpeg", "-v", "error", "-i", proxy, "-vf",
                "fps=4,scale=256:-2,scdet=threshold=100,signalstats,blurdetect,"
                f"metadata=print:file={tmp}", "-an", "-f", "null", "-"])
    rows, cur = [], None
    try:
        text = tmp.read_text()
    except OSError:
        text = ""
    tmp.unlink(missing_ok=True)
    if out.returncode != 0 and not text:
        raise RuntimeError("could not read the frames")
    for line in text.splitlines():
        if line.startswith("frame:"):
            m = re.search(r"pts_time:([\d.]+)", line)
            cur = {"t": float(m.group(1)) if m else 0.0}
            rows.append(cur)
        elif cur is not None and "=" in line:
            k, _, v = line.partition("=")
            key = {"lavfi.scd.score": "cut", "lavfi.signalstats.YAVG": "y",
                   "lavfi.signalstats.SATAVG": "sat", "lavfi.blur": "blur"}.get(k.strip())
            if key:
                try:
                    cur[key] = float(v)
                except ValueError:
                    pass
    return rows


def _loudness(proxy: str) -> list[tuple[float, float]]:
    """RMS level (dB) every 0.25 s, for cheers, laughter, speech: moments with sound."""
    tmp = Path(proxy).with_suffix(".rms.txt")
    _run(["ffmpeg", "-v", "error", "-i", proxy, "-vn", "-af",
          "aresample=48000,asetnsamples=n=12000,astats=metadata=1:reset=1,"
          f"ametadata=print:key=lavfi.astats.Overall.RMS_level:file={tmp}", "-f", "null", "-"])
    out, t = [], None
    try:
        for line in tmp.read_text().splitlines():
            if line.startswith("frame:"):
                m = re.search(r"pts_time:([\d.]+)", line)
                t = float(m.group(1)) if m else None
            elif "RMS_level" in line and t is not None:
                try:
                    v = float(line.split("=", 1)[1])
                    out.append((t, v if math.isfinite(v) else -90.0))
                except ValueError:
                    pass
    except OSError:
        pass
    tmp.unlink(missing_ok=True)
    return out


def _moments(sig: list[dict], loud: list[tuple[float, float]], seconds: float) -> list[dict]:
    """Split a video into moments: at its own camera cuts, and long takes every ~4.5 s."""
    cuts = [0.0]
    for r in sig:
        if r.get("cut", 0) >= SCENE_CUT and r["t"] - cuts[-1] >= 0.8:
            cuts.append(r["t"])
    edges = cuts + [seconds]
    spans = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < MOMENT_MIN:
            continue
        if b - a > MOMENT_MAX:
            n = max(2, round((b - a) / 4.5))
            step = (b - a) / n
            spans += [(a + i * step, a + (i + 1) * step, i > 0) for i in range(n)]
        else:
            spans.append((a, b, False))
    out = []
    for k, (a, b, cont) in enumerate(spans):
        rs = [r for r in sig if a <= r["t"] < b and r.get("cut", 0) < SCENE_CUT]
        ls = [v for t, v in loud if a <= t < b]
        blur = sum(r.get("blur", 0) for r in rs) / len(rs) if rs else 0
        y = sum(r.get("y", 128) for r in rs) / len(rs) if rs else 128
        motion = sum(r.get("cut", 0) for r in rs) / len(rs) if rs else 0
        problems = []
        if blur > 9:
            problems.append("blurry")
        if y < 40:
            problems.append("dark")
        if y > 220:
            problems.append("overexposed")
        if motion > 6.5:
            problems.append("shaky")
        q = 8.0 - max(0.0, blur - 6) * 0.8 - (3 if y < 40 else 0) - (2 if y > 220 else 0) \
            - (1.5 if motion > 6.5 else 0)
        out.append({"k": k, "from": round(a, 2), "to": round(b, 2), "take": "same" if cont else "new",
                    "blur": round(blur, 2), "bright": round(y, 1), "motion": round(motion, 2),
                    "loud": round(sum(ls) / len(ls), 1) if ls else None,
                    "problems": problems, "cpu_quality": round(max(0.0, min(10.0, q)), 1)})
    return out


def _analyse_video(row) -> None:
    info = _jl(row["info"], {})
    sig = _signals(row["proxy"])
    loud = _loudness(row["proxy"]) if info.get("audio") else []
    moments = _moments(sig, loud, float(info.get("seconds") or 0))
    # A thumbnail per moment (its middle), for the moments list and the shot picture.
    for m in moments:
        th = Path(row["proxy"]).parent / f"{row['id']}_m{m['k']}.jpg"
        _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{(m['from'] + m['to']) / 2:.2f}", "-i",
              row["proxy"], "-frames:v", "1", "-vf", "scale=320:-2", "-q:v", "4", str(th)], 60)
        m["thumb"] = str(th) if th.exists() else None
    _set(row["id"], analysis=json.dumps({"moments": moments, "watched": False}))


async def _analyse_music_file(path: str) -> dict:
    out = await asyncio.to_thread(_run, ["ffmpeg", "-v", "error", "-i", path, "-t", "900", "-ac", "1",
                                         "-ar", "22050", "-f", "wav", "pipe:1"], 300)
    if out.returncode != 0 or not out.stdout:
        raise RuntimeError("could not read the song")
    async with httpx.AsyncClient(timeout=600) as c:
        r = await c.post(f"{cfg.TTS_URL}/analyze_music",
                         files={"audio": ("song.wav", out.stdout, "audio/wav")})
    if r.status_code != 200:
        raise RuntimeError(f"the beat finder said {r.status_code}: {r.text[:200]}")
    return r.json()


# Whisper writes these over music, wind or silence; they are not speech.
_NOT_SPEECH = re.compile(r"^(thank you( for watching)?|thanks for watching|you|bye|subtitles? by.*|"
                         r"\W*|music|\[.*\]|\(.*\)|♪.*|so+|um+|uh+|hmm+|okay|ok)[.!?]*$", re.I)


def _speech_marks(row) -> dict:
    """Where people speak (Whisper on the CPU, in the speech service), sentence by sentence.
    Only lines over real sound are kept: Whisper invents "Thank you." over music and wind."""
    info = _jl(row["info"], {})
    if not info.get("audio"):
        return {"speech": [], "speech_done": True}
    loud = _loudness(row["proxy"]) if row["proxy"] else []
    # Talking needs sound at speaking level for a couple of seconds; a quiet or silent clip is
    # not worth ~2x its length of CPU.
    run = best = 0
    for _, v in loud:
        run = run + 1 if v > -38 else 0
        best = max(best, run)
    if loud and best < 8:                # 8 x 0.25 s
        return {"speech": [], "speech_done": True, "speech_skipped": "quiet"}
    secs = min(float(info.get("seconds") or 0), 1200.0)
    out = _run(["ffmpeg", "-v", "error", "-i", row["proxy"] or row["path"], "-t", f"{secs:.2f}", "-vn",
                "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"], 600)
    if out.returncode != 0 or len(out.stdout) < 32000:
        return {"speech": [], "speech_done": True}
    try:
        r = httpx.post(f"{cfg.TTS_URL}/speech_marks", files={"audio": ("a.wav", out.stdout, "audio/wav")},
                       timeout=httpx.Timeout(1800, connect=10))
        r.raise_for_status()
        j = r.json()
    except Exception as exc:                                   # noqa: BLE001
        log.info("speech marks for %s unavailable: %s", row["name"], exc)
        return {"speech": [], "speech_done": True, "speech_failed": True}
    segs = j.get("segments") or []
    texts = [re.sub(r"\W+", "", str(x.get("text") or "")).lower() for x in segs]
    keep = []
    for i, sgm in enumerate(segs):
        a, b, text = float(sgm["from"]), float(sgm["to"]), str(sgm.get("text") or "").strip()
        if b - a < 0.4 or not text or _NOT_SPEECH.match(text):
            continue
        flat = re.sub(r"\s+", "", text)
        if re.search(r"(.{2,16}?)\1{2,}", flat):
            continue                     # a loop ("add the egg and mix" x8): Whisper over noise
        if texts[i] and ((i > 0 and texts[i - 1] == texts[i]) or (i + 1 < len(texts) and texts[i + 1] == texts[i])):
            continue                     # the same line again and again: not speech
        cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u1000-\u109f]", text))
        rate = (cjk / 3.0 + len(re.findall(r"[A-Za-z\u0900-\u097F]+", text))) / max(0.1, b - a)
        if b - a > 2.5 and rate < 0.7:
            continue                     # a few words stretched over seconds: noise, not speech
        lv = [v for t, v in loud if a <= t < b]
        if lv and sum(lv) / len(lv) < -42:
            continue                     # whisper-quiet: background voices or nothing
        keep.append({"from": round(a, 2), "to": round(min(b, secs), 2), "text": text[:300]})
    return {"speech": keep, "speech_done": True, "language": j.get("language")}


async def _prepare_one(mid: str) -> None:
    row = db.one("SELECT * FROM prod_media WHERE id=?", (mid,))
    if row is None:
        return
    try:
        async with _cpu:
            if row["kind"] == "video":
                _set(mid, message="Making a preview copy")
                await asyncio.to_thread(_prepare_video, row)
                _set(mid, status="analysing", message="Finding the shots and checking sharpness")
                await asyncio.to_thread(_analyse_video, db.one("SELECT * FROM prod_media WHERE id=?",
                                                               (mid,)))
            elif row["kind"] == "photo":
                _set(mid, message="Preparing the photo")
                await asyncio.to_thread(_prepare_photo, row)
                _set(mid, status="watching", message="Waiting for its turn on the GPU to be looked at")
            else:
                _set(mid, message="Reading the song")
                await asyncio.to_thread(_prepare_music, row)
                _set(mid, status="analysing", message="Finding the beats and the song's parts")
                a = await _analyse_music_file(row["path"])
                _set(mid, status="ready", analysis=json.dumps(a),
                     message=f"{a.get('bpm', 0):.0f} BPM · {len(a.get('sections') or [])} parts")
        if row["kind"] == "video":
            # Listening for speech happens beside the watching (worker loop): Whisper on the CPU
            # takes ~1.9x the clip's length, too slow to hold every upload back (2026-12-01).
            _set(mid, status="watching", message="Waiting for its turn on the GPU to be watched")
    except Exception as exc:                                   # noqa: BLE001
        log.warning("footage %s (%s) failed: %s", mid, row["name"], exc)
        _set(mid, status="failed", error=str(exc)[:400], message="Could not be used")
    finally:
        _busy.discard(mid)


_listen_sem = asyncio.Semaphore(1)       # the speech service's Whisper runs one clip at a time


async def _listen(mid: str) -> None:
    try:
        async with _listen_sem:
            cur = db.one("SELECT * FROM prod_media WHERE id=?", (mid,))
            if cur is None or cur["kind"] != "video" or not cur["proxy"]:
                return
            sp = await asyncio.to_thread(_speech_marks, cur)
            row = db.one("SELECT analysis FROM prod_media WHERE id=?", (mid,))
            if row is None:
                return
            an = _jl(row["analysis"], {})
            an.update(sp)
            _set(mid, analysis=json.dumps(an))
    except Exception as exc:                                   # noqa: BLE001
        log.warning("listening to %s failed: %s", mid, exc)
        row = db.one("SELECT analysis FROM prod_media WHERE id=?", (mid,))
        if row is not None:
            an = _jl(row["analysis"], {})
            an.update(speech=[], speech_done=True, speech_failed=True)
            _set(mid, analysis=json.dumps(an))
    finally:
        _busy.discard("listen:" + mid)


def _wants_speech(pid: str) -> bool:
    """Listening costs ~2x a clip's length of CPU (and shares Whisper with voice cloning), so it
    runs only for productions that will use talking: travel or recipe (chosen on the New
    production form or in a cut), or a cut that asks to keep talking; a montage never listens."""
    p = db.one("SELECT params_json FROM projects WHERE id=?", (pid,))
    if p is None:
        return False
    params = json.loads(p["params_json"] or "{}")
    kind = ((params.get("_cut") or {}).get("settings") or {}).get("kind") or \
        (params.get("format_answers") or {}).get("cut_kind")
    cut = params.get("_cut") or {}
    if cut.get("status") in ("queued", "music", "watching", "planning") and (cut.get("settings") or {}).get("keep_talk"):
        return True
    return kind in ("travel", "recipe")      # product cuts use talking only when asked


def speech_pending(pid: str) -> int:
    """Videos still being listened to (a cut that keeps talking waits for them)."""
    n = 0
    for r in db.query("SELECT analysis, status FROM prod_media WHERE project_id=? AND kind='video' "
                      "AND status NOT IN ('failed','uploading')", (pid,)):
        if not _jl(r["analysis"], {}).get("speech_done"):
            n += 1
    return n


# =========================================================================== watch (GPU)

WATCH_RULES = """\
You help a video editor choose the best moments of a person's own footage (phone videos and
photos). Each picture is ONE moment of a clip: frames A-D in time order, each labelled with its
time in the clip. Describe ONLY what is visible; never guess names or events you cannot see.

For each moment give:
- what: one plain line, under 18 words: who does what, where (e.g. "two kids jump off a jetty
  into green water, splash").
- who: the people visible, described by look ("girl in red dress, older man in white kurta"),
  or "nobody".
- shot: wide | medium | close | detail.
- tags: up to 6 single words (beach, food, dance, sunset, group, selfie, car, crowd, laughing...).
- quality 0-10: sharp, well lit, steady, the subject well framed and not cut off. A blurry,
  dark, shaky, tilted or blocked moment is 0-3.
- interest 0-10: is this worth showing in a highlight video? Faces with emotion, action, a
  beautiful view, a peak moment = high; a floor, a pocket, an empty corridor, a dull pan = low.
- best and until: the frame letters where the best part starts and ends (A..D).
- problems: any of blurry, shaky, dark, overexposed, obstructed, tilted, nothing_happens.
- center 0-100: where the main subject (the people or thing that matters) is across the frame,
  left edge 0, right edge 100 -- the video may be cropped to a narrow vertical frame around it.
- spread 0-100: how much of the frame's width the important people/things span together (one
  face 20-30; two people at either side of a table 80-95; a landscape with no subject 100).
- roles: every one of these that clearly fits, else []: """ + ", ".join(cutkinds.ROLES) + """.
  talking_to_camera = someone looks into the lens and speaks; product_closeup = one object fills
  much of the frame; cooking_process = food in a pan/pot/oven changing (stirring, frying,
  simmering); food_finished / plated_dish = the dish ready to eat; establishing_wide = a wide view
  that shows where this is.
- subject: the main object, dish or place in view in 1-4 words ("red sneaker", "butter chicken",
  "temple gate"), or "" when it is people or nothing in particular."""

PHOTO_RULES = """\
You help a video editor choose the best of a person's own photos. Each picture is one photo,
labelled P<n>. Describe ONLY what is visible.
For each photo: what (one line, under 18 words), who (people by look, or "nobody"), shot
(wide | medium | close | detail), tags (up to 6 words), quality 0-10 (sharp, well lit, well
framed), interest 0-10 (worth showing in a highlight video), problems (blurry, dark,
overexposed, obstructed, tilted, nothing_happens), center 0-100 (where the main subject is across
the photo, left 0 to right 100), spread 0-100 (how much of the width the important people/things
span together), roles (every one that clearly fits, else []: """ + ", ".join(cutkinds.ROLES) + """),
subject (the main object, dish or place in 1-4 words, or ""), and same_as: the label of an EARLIER
photo in this set that is nearly the same picture (a burst, a retake), else ""."""

_ITEM = {"type": "object", "properties": {
    "id": {"type": "string"}, "what": {"type": "string"}, "who": {"type": "string"},
    "shot": {"type": "string", "enum": ["wide", "medium", "close", "detail"]},
    "tags": {"type": "array", "items": {"type": "string"}},
    "quality": {"type": "integer"}, "interest": {"type": "integer"},
    "problems": {"type": "array", "items": {"type": "string"}},
    "center": {"type": "integer"}, "spread": {"type": "integer"},
    "roles": {"type": "array", "items": {"type": "string", "enum": cutkinds.ROLES}},
    "subject": {"type": "string"}},
    "required": ["id", "what", "who", "shot", "tags", "quality", "interest", "problems", "center",
                 "spread", "roles", "subject"]}
MOMENT_SCHEMA = {"type": "object", "properties": {"moments": {"type": "array", "items": {
    **_ITEM, "properties": {**_ITEM["properties"],
                            "best": {"type": "string", "enum": ["A", "B", "C", "D"]},
                            "until": {"type": "string", "enum": ["A", "B", "C", "D"]}},
    "required": _ITEM["required"] + ["best", "until"]}}}, "required": ["moments"]}
PHOTO_SCHEMA = {"type": "object", "properties": {"photos": {"type": "array", "items": {
    **_ITEM, "properties": {**_ITEM["properties"], "same_as": {"type": "string"}},
    "required": _ITEM["required"] + ["same_as"]}}}, "required": ["photos"]}


def _frame_times(m: dict) -> list[float]:
    a, b = m["from"], m["to"]
    return [a + (b - a) * f for f in (0.12, 0.37, 0.62, 0.87)]


def _sheet(proxy: str, m: dict, label: str) -> bytes:
    """Four frames of a moment in a 2x2 sheet, each stamped with its letter and time."""
    from PIL import Image, ImageDraw
    frames = []
    for t in _frame_times(m):
        out = _run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", proxy, "-frames:v", "1",
                    "-vf", "scale=300:300:force_original_aspect_ratio=decrease", "-f", "image2pipe",
                    "-vcodec", "mjpeg", "pipe:1"], 60)
        try:
            frames.append(Image.open(io.BytesIO(out.stdout)).convert("RGB"))
        except Exception:                                      # noqa: BLE001
            frames.append(Image.new("RGB", (300, 169)))
    w = max(f.width for f in frames)
    h = max(f.height for f in frames)
    sheet = Image.new("RGB", (w * 2 + 6, h * 2 + 34), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    d.text((6, 6), label, fill=(255, 210, 120))
    for i, (f, t) in enumerate(zip(frames, _frame_times(m))):
        x, y = (i % 2) * (w + 6), 28 + (i // 2) * (h + 6)
        sheet.paste(f, (x, y))
        tag = f"{'ABCD'[i]}  {fmt_t(t)}"
        d.rectangle([x, y, x + 8 + 7 * len(tag), y + 16], fill=(0, 0, 0))
        d.text((x + 4, y + 2), tag, fill=(255, 255, 255))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _photo_card(path: str, label: str) -> bytes:
    from PIL import Image, ImageDraw
    im = Image.open(path).convert("RGB")
    im.thumbnail((448, 448))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 12 + 8 * len(label), 20], fill=(0, 0, 0))
    d.text((5, 4), label, fill=(255, 210, 120))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


async def _see(turn, messages: list, schema: dict, num_predict: int = 2500) -> dict:
    """One look with the person's thinking model: the 27B on Ollama, or Flash-Next."""
    import base64
    from app import agent
    for m in messages:
        if m.get("images"):
            m["images"] = [base64.b64encode(b).decode() if isinstance(b, bytes) else b
                           for b in m["images"]]
    await turn.renew()
    payload = {"model": cfg.PLANNER_MODEL, "stream": False, "think": False, "format": schema,
               "messages": messages,
               "options": {"num_ctx": 16384, "temperature": 0.2, "num_predict": num_predict}}
    if agent._use_flash(payload):
        if not getattr(turn, "_flash_ready", False):
            await agent._drop_27b_from_card()
            turn._flash_ready = True
        async with httpx.AsyncClient(timeout=httpx.Timeout(1200, connect=10)) as c:
            r = await c.post(f"{cfg.PLANNER_LLM_URL}/v1/chat/completions",
                             json=agent._to_openai(payload, False))
        r.raise_for_status()
        msg = ((r.json().get("choices") or [{}])[0].get("message") or {})
        return agent._parse_json(msg.get("content") or "") or {}
    res = await agent._ollama("/api/chat", payload, timeout=900)
    return agent._parse_json((res.get("message") or {}).get("content", "")) or {}


def _clip_int(v, lo=0, hi=10) -> int:
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return 5


def _merge_analysis(mid: str, **kw) -> None:
    """Write some keys of a file's analysis over the CURRENT record: the watching (GPU) and the
    listening (Whisper) run side by side and must not overwrite each other's results."""
    row = db.one("SELECT analysis FROM prod_media WHERE id=?", (mid,))
    if row is None:
        return
    an = _jl(row["analysis"], {})
    an.update(kw)
    _set(mid, analysis=json.dumps(an))


def _roles(v) -> list[str]:
    return [r for r in dict.fromkeys(str(x).strip().lower() for x in (v or [])) if r in cutkinds.ROLES][:6]


def _brief_line(pid: str) -> str:
    cut = _cut_state(pid)
    brief = (cut.get("settings") or {}).get("brief") or ""
    if not brief:
        p = db.one("SELECT story FROM projects WHERE id=?", (pid,))
        brief = (p["story"] or "") if p else ""
    brief = brief.strip()[:600]
    return f"\nThe person says the video is about: \"{brief}\". Judge interest with that in mind." \
        if brief else ""


async def _watch_video(turn, row) -> None:
    an = _jl(row["analysis"], {})
    moments = an.get("moments") or []
    todo = [m for m in moments if "what" not in m]
    for i in range(0, len(todo), 5):
        batch = todo[i:i + 5]
        n = len([m for m in moments if "what" in m])
        _set(row["id"], message=f"Watching: {n} of {len(moments)} moments")
        sheets = await asyncio.to_thread(lambda: [_sheet(row["proxy"], m, f"M{m['k']}  "
                                                         f"{fmt_t(m['from'])}-{fmt_t(m['to'])}")
                                                  for m in batch])
        lines = "\n".join(f"Picture {j + 1} = moment M{m['k']} ({fmt_t(m['from'])}-"
                          f"{fmt_t(m['to'])}, {m['to'] - m['from']:.1f} s)" for j, m in enumerate(batch))
        out = await _see(turn, [{"role": "system", "content": WATCH_RULES + _brief_line(row["project_id"])},
                                {"role": "user", "images": sheets,
                                 "content": f"Clip \"{row['name']}\".\n{lines}\n"
                                            "Answer for every moment, ids M<n>."}], MOMENT_SCHEMA)
        got = {str(x.get("id", "")).strip().upper().lstrip("M"): x for x in out.get("moments") or []
               if isinstance(x, dict)}
        for j, m in enumerate(batch):
            x = got.get(str(m["k"])) or ((out.get("moments") or [None] * 9)[j]
                                        if len(out.get("moments") or []) == len(batch) else None)
            if not isinstance(x, dict):
                m["what"] = ""           # looked at, nothing usable came back
                continue
            ft = _frame_times(m)
            bi = "ABCD".find(str(x.get("best") or "A")[:1])
            ui = "ABCD".find(str(x.get("until") or "D")[:1])
            bi, ui = max(0, bi), max(0, ui)
            if ui < bi:
                bi, ui = ui, bi
            m.update(what=str(x.get("what") or "")[:200], who=str(x.get("who") or "")[:160],
                     shot=x.get("shot") if x.get("shot") in ("wide", "medium", "close", "detail") else "",
                     tags=[str(t)[:24].lower() for t in (x.get("tags") or [])][:6],
                     quality=_clip_int(x.get("quality")), interest=_clip_int(x.get("interest")),
                     center=_clip_int(x.get("center", 50), 0, 100),
                     spread=_clip_int(x.get("spread", 50), 0, 100),
                     roles=_roles(x.get("roles")), subject=str(x.get("subject") or "")[:40],
                     best_from=round(max(m["from"], ft[bi] - 0.4), 2),
                     best_to=round(min(m["to"], ft[ui] + 0.6), 2),
                     problems=sorted(set(m.get("problems") or []) |
                                     {str(p) for p in (x.get("problems") or [])[:5]}))
        _merge_analysis(row["id"], moments=moments)
        await _step_aside(turn)
    good = [m for m in moments if m.get("quality", 0) >= 5 and m.get("interest", 0) >= 5]
    _merge_analysis(row["id"], moments=moments, watched=True)
    _set(row["id"], status="ready", message=f"{len(moments)} moments · {len(good)} strong")


async def _watch_photos(turn, rows: list) -> None:
    for i in range(0, len(rows), 6):
        batch = rows[i:i + 6]
        for r in batch:
            _set(r["id"], message="Being looked at")
        cards = await asyncio.to_thread(lambda: [_photo_card(r["proxy"], f"P{r['idx']}") for r in batch])
        lines = "\n".join(f"Picture {j + 1} = P{r['idx']} (\"{r['name']}\")" for j, r in enumerate(batch))
        out = await _see(turn, [{"role": "system", "content": PHOTO_RULES + _brief_line(batch[0]["project_id"])},
                                {"role": "user", "images": cards,
                                 "content": f"{lines}\nAnswer for every photo, ids P<n>."}], PHOTO_SCHEMA)
        got = {str(x.get("id", "")).strip().upper().lstrip("P"): x for x in out.get("photos") or []
               if isinstance(x, dict)}
        for r in batch:
            x = got.get(str(r["idx"])) or {}
            same = str(x.get("same_as") or "").strip().upper().lstrip("P")
            a = {"what": str(x.get("what") or "")[:200], "who": str(x.get("who") or "")[:160],
                 "shot": x.get("shot") or "", "tags": [str(t)[:24].lower() for t in x.get("tags") or []][:6],
                 "quality": _clip_int(x.get("quality")), "interest": _clip_int(x.get("interest")),
                 "problems": [str(p) for p in (x.get("problems") or [])[:5]],
                 "center": _clip_int(x.get("center", 50), 0, 100),
                 "spread": _clip_int(x.get("spread", 50), 0, 100),
                 "roles": _roles(x.get("roles")), "subject": str(x.get("subject") or "")[:40],
                 "same_as": same if same.isdigit() and same != str(r["idx"]) else ""}
            _set(r["id"], status="ready", analysis=json.dumps(a),
                 message=f"quality {a['quality']}/10 · interest {a['interest']}/10")
        await _step_aside(turn)


async def _step_aside(turn) -> None:
    """A person waiting for the assistant goes first; the watching carries on right after."""
    from app import agent
    if agent.planner_wanted() and getattr(turn, "held", False):
        await turn.release()
        await turn.acquire()
        turn._flash_ready = False


async def _watch_project(pid: str) -> None:
    from app import agent
    rows = db.query("SELECT * FROM prod_media WHERE project_id=? AND status='watching' ORDER BY idx",
                    (pid,))
    if not rows:
        return
    agent.use_planner_of(rows[0]["user_id"])
    turn = agent.GpuTurn(None, say=lambda t: None, urgent=False)
    try:
        await turn.acquire()
        for r in [x for x in rows if x["kind"] == "video"]:
            try:
                await _watch_video(turn, db.one("SELECT * FROM prod_media WHERE id=?", (r["id"],)))
            except Exception as exc:                           # noqa: BLE001
                log.warning("watching %s failed: %s", r["name"], exc)
                # The moments are still usable from the signal analysis alone.
                _set(r["id"], status="ready", message="Ready (not watched: the model was unavailable)")
        photos = [x for x in rows if x["kind"] == "photo"]
        if photos:
            try:
                await _watch_photos(turn, photos)
            except Exception as exc:                           # noqa: BLE001
                log.warning("looking at photos failed: %s", exc)
                for r in photos:
                    _set(r["id"], status="ready", analysis=json.dumps({"quality": 6, "interest": 5}),
                         message="Ready (not looked at: the model was unavailable)")
    finally:
        await turn.release()


# =========================================================================== the catalogue

def _score(x: dict) -> float:
    q = x.get("quality", x.get("cpu_quality", 5))
    return 0.55 * x.get("interest", 5) + 0.45 * q


def _when(info: dict, offset: float = 0.0) -> tuple[float | None, str | None]:
    """(sortable epoch seconds, local ISO time) of a point `offset` s into a file."""
    from datetime import datetime, timedelta
    t_utc, t_loc = info.get("taken_utc"), info.get("taken")
    try:
        base = datetime.fromisoformat(t_utc or t_loc) if (t_utc or t_loc) else None
    except ValueError:
        base = None
    if base is None:
        return None, None
    ep = (base - datetime(1970, 1, 1)).total_seconds() + offset
    loc = None
    if t_loc:
        try:
            loc = (datetime.fromisoformat(t_loc) + timedelta(seconds=offset)).isoformat(timespec="seconds")
        except ValueError:
            loc = None
    return ep, loc


def _talk_pieces(speech: list[dict], seconds: float) -> list[dict]:
    """Spoken lines joined into pieces a shot can hold whole: lines less than 0.9 s apart, up to
    ~12 s. A piece always starts and ends between sentences."""
    out, cur = [], None
    for sg in speech or []:
        if cur and sg["from"] - cur["to"] < 0.9 and sg["to"] - cur["from"] <= 12.0:
            cur["to"] = sg["to"]
            cur["lines"].append(sg)
        else:
            if cur:
                out.append(cur)
            cur = {"from": sg["from"], "to": sg["to"], "lines": [sg]}
    if cur:
        out.append(cur)
    res = []
    for p in out:
        a, b = max(0.0, p["from"] - 0.15), min(seconds or p["to"] + 0.3, p["to"] + 0.3)
        if b - a >= 1.2:
            res.append({"from": round(a, 2), "to": round(b, 2),
                        "says": " ".join(x["text"] for x in p["lines"]),
                        "lines": [{"from": round(x["from"] - a, 2), "to": round(x["to"] - a, 2),
                                   "text": x["text"]} for x in p["lines"]]})
    return res


def catalogue(pid: str) -> list[dict]:
    """Every usable piece of footage as one item: a video moment, a photo, or a piece of talk
    (V<n>.t<k>: someone speaking, cut between sentences)."""
    out = []
    for r in db.query("SELECT * FROM prod_media WHERE project_id=? AND kind IN ('video','photo') "
                      "AND status='ready' ORDER BY idx", (pid,)):
        if r["use"] == "never":
            continue
        info, an = _jl(r["info"], {}), _jl(r["analysis"], {})
        place = geo.label(info.get("place"))
        common = {"media": r["id"], "name": r["name"], "idx": r["idx"],
                  "portrait": info.get("height", 1) >= info.get("width", 1),
                  "w": info.get("width"), "h": info.get("height"), "place": place or None}
        if r["kind"] == "photo":
            ep, loc = _when(info)
            out.append({"id": f"P{r['idx']}", "kind": "photo", "seconds": None,
                        "must": r["use"] == "must", **common, **{k: an.get(k) for k in (
                            "what", "who", "shot", "tags", "problems", "same_as", "center", "spread",
                            "subject")}, "roles": an.get("roles"),
                        "quality": an.get("quality", 6), "interest": an.get("interest", 5),
                        "t": ep, "taken": loc, "day": loc[:10] if loc else None})
            continue
        moments = [m for m in an.get("moments") or []]
        speech = an.get("speech") or []
        # How far each moment's take runs on unbroken (for sped-up cooking shots).
        take_to: dict[int, float] = {}
        end = None
        for m in reversed(moments):
            if end is None:
                end = m["to"]            # the last moment of a take (seen from the right)
            take_to[m["k"]] = end
            if m.get("take") != "same":
                end = None               # this moment starts its take; the one before is another
        for m in moments:
            if m.get("use") == "never":
                continue
            ep, loc = _when(info, m["from"])
            talking = sum(max(0.0, min(m["to"], sg["to"]) - max(m["from"], sg["from"])) for sg in speech)
            out.append({"id": f"V{r['idx']}.{m['k']}", "kind": "video", **common,
                        "from": m["from"], "to": m["to"], "take_to": take_to.get(m["k"], m["to"]),
                        "best_from": m.get("best_from", m["from"]), "best_to": m.get("best_to", m["to"]),
                        "seconds": round(m["to"] - m["from"], 2), "motion": m.get("motion", 0),
                        "loud": m.get("loud"), "loud_speech": talking > 0.5,
                        "must": r["use"] == "must" or m.get("use") == "must",
                        "what": m.get("what"), "who": m.get("who"), "shot": m.get("shot"),
                        "tags": m.get("tags") or [], "problems": m.get("problems") or [],
                        "roles": m.get("roles"), "subject": m.get("subject"),
                        "center": m.get("center"), "spread": m.get("spread"),
                        "quality": m.get("quality", m.get("cpu_quality", 5)),
                        "interest": m.get("interest", 5),
                        "t": ep, "taken": loc, "day": loc[:10] if loc else None})
        for k, p in enumerate(_talk_pieces(speech, float(info.get("seconds") or 0))):
            # What is on screen while they talk: the moment overlapping the piece most.
            ov = max(moments, key=lambda m: min(m["to"], p["to"]) - max(m["from"], p["from"]), default=None)
            if ov is not None and ov.get("use") == "never":
                continue
            ov = ov or {}
            ep, loc = _when(info, p["from"])
            out.append({"id": f"V{r['idx']}.t{k + 1}", "kind": "video", **common, "talk": True,
                        "says": p["says"], "lines": p["lines"], "from": p["from"], "to": p["to"],
                        "take_to": p["to"], "best_from": p["from"], "best_to": p["to"],
                        "seconds": round(p["to"] - p["from"], 2), "motion": ov.get("motion", 0),
                        "loud": ov.get("loud"), "loud_speech": True, "must": False,
                        "what": ov.get("what"), "who": ov.get("who"), "shot": ov.get("shot"),
                        "tags": ov.get("tags") or [], "problems": ov.get("problems") or [],
                        "roles": ov.get("roles"), "subject": ov.get("subject"),
                        "center": ov.get("center"), "spread": ov.get("spread"),
                        "quality": ov.get("quality", ov.get("cpu_quality", 5)),
                        "interest": max(5, ov.get("interest", 5)), "moment": ov.get("k"),
                        "t": ep, "taken": loc, "day": loc[:10] if loc else None})
    for x in out:
        x["score"] = round(_score(x), 2)
    # "filmed #": the order things were filmed in, for planners that must keep it.
    for n, x in enumerate(sorted(out, key=cutkinds.order_key)):
        x["order"] = n + 1
    return out


def montage_items(items: list[dict]) -> list[dict]:
    """The music montage works on moments and photos; talk pieces are for the other kinds."""
    return [x for x in items if not x.get("talk")]


def recommend(pid: str) -> dict:
    """What the studio suggests for the cut, from the footage itself -- shown next to each
    choice so the person can pick with a reason, and given to the assistant."""
    every = catalogue(pid)
    items = montage_items(every)
    strong = [x for x in items if x["score"] >= 6]
    media = db.query("SELECT kind, info, status, analysis FROM prod_media WHERE project_id=?", (pid,))
    vids = [_jl(m["info"], {}) for m in media if m["kind"] == "video" and m["status"] == "ready"]
    portrait = sum(1 for v in vids if v.get("height", 0) >= v.get("width", 0))
    photos = sum(1 for m in media if m["kind"] == "photo")
    shape = "9:16" if (portrait * 2 >= len(vids) if vids else True) else "16:9"
    usable_s = sum(min(4.0, x["seconds"] or 3.0) for x in strong)
    length = 15 if usable_s < 25 else 30 if usable_s < 70 else 60
    why_len = (f"{len(strong)} strong moment{'s' if len(strong) != 1 else ''} "
               f"(about {usable_s:.0f} s of good footage)")
    action = sum(1 for x in strong if x.get("motion", 0) > 3 or x.get("shot") == "wide")
    pace = "energetic" if strong and action / len(strong) > 0.6 else "upbeat" if len(strong) > 8 else "calm"
    # When and where: for the kind suggestion and the travel title.
    infos = [_jl(m["info"], {}) for m in media if m["kind"] in ("video", "photo")]
    # Places in the order they were visited (by capture time), for the travel title.
    visit = sorted([i for i in infos if i.get("place")], key=lambda i: i.get("taken_utc") or i.get("taken") or "~")
    places = list(dict.fromkeys(geo.label(i.get("place")) for i in visit))
    days = sorted({str(i["taken"])[:10] for i in infos if i.get("taken")})
    talk = [x for x in every if x.get("talk")]
    kind, kind_why = cutkinds.suggest_kind(items, len(places), len(days))
    when = cutkinds.month_year(every)
    names = places[:3]
    where = (", ".join(names[:-1]) + " & " + names[-1]) if len(names) > 1 else (names[0] if names else "")
    title = (where + (f", {when}" if when else "")) if where else (when or "")
    return {"length": length, "length_why": why_len, "aspect": shape,
            "aspect_why": (f"{portrait} of {len(vids)} videos are vertical" if vids else
                           "photos only: vertical suits phones"),
            "pace": pace, "strong": len(strong), "items": len(items), "photos": photos,
            "seconds_good": round(usable_s), "kind": kind, "kind_why": kind_why,
            "places": places[:12], "days": len(days), "timed": sum(1 for i in infos if i.get("taken")),
            "talk": len(talk), "talk_s": round(sum(x["seconds"] for x in talk)), "trip_title": title,
            "theme": cutkinds.auto_theme(kind, "", pace)}


# =========================================================================== the cut

def _cut_state(pid: str) -> dict:
    p = db.one("SELECT params_json FROM projects WHERE id=?", (pid,))
    return (json.loads(p["params_json"] or "{}") if p else {}).get("_cut") or {}


def _save_cut(pid: str, **kw) -> dict:
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    params = db.params_of(project)
    cut = params.get("_cut") or {}
    cut.update(kw)
    cut["at"] = db.now()
    params["_cut"] = cut
    db.set_params(pid, params)
    return cut


def start_cut(project, user: auth.User, settings: dict) -> dict:
    pid = project["id"]
    cur = _cut_state(pid)
    if cur.get("status") in ("queued", "music", "watching", "planning", "applying"):
        raise HTTPException(409, "a cut is already being made; stop it first or wait")
    s = {"brief": str(settings.get("brief") or "").strip()[:1500]}
    kind = settings.get("kind") if settings.get("kind") in cutkinds.KINDS else "montage"
    s["kind"] = kind
    s["answers"] = cutkinds.clean_answers(kind, settings.get("answers"))
    theme = str(settings.get("theme") or settings.get("template") or "auto")
    tdata = template_for(user, theme) if theme != "auto" else None
    s["theme_choice"] = theme if tdata else "auto"
    length = settings.get("length", "auto")
    try:
        s["length"] = length if length in ("song", "auto") else max(5, min(600, int(float(length))))
    except (TypeError, ValueError):
        s["length"] = "auto"
    s["pace"] = settings.get("pace") if settings.get("pace") in (*PACES, "auto") else "auto"
    if kind == "product":
        # "Where will it run?" sets the shape and the length (the research's platform norms).
        shape, secs = cutkinds.WHERE.get(s["answers"].get("where") or "social", ("9:16", 20))
        settings = {**settings, "aspect": settings.get("aspect") or shape}
        if s["length"] in ("auto", "song"):
            s["length"] = secs
    elif kind in ("recipe", "travel") and s["length"] in ("auto", "song"):
        s["length"] = cutkinds.KINDS[kind]["length"]
    if kind == "travel" and not s["answers"].get("title"):
        s["answers"]["title"] = recommend(pid).get("trip_title") or ""
    if kind == "recipe" and s["answers"].get("style") == "talk" or kind == "travel" and s["answers"].get("talk"):
        s["keep_talk"] = True
    elif kind == "product":
        # Product ads are music and captions first (the research); a spoken line is used only
        # when asked for, so a product cut never waits for the listening.
        s["keep_talk"] = bool(settings.get("keep_talk", False))
    else:
        s["keep_talk"] = False
    s["subtitles"] = bool(settings.get("subtitles", True))
    music = settings.get("music") if isinstance(settings.get("music"), dict) else {}
    mkind = music.get("kind") if music.get("kind") in ("song", "write", "none", "keep", "last") else "write"
    if mkind == "last":
        prev = _cut_state(pid).get("music_clip")
        if not prev or not db.one("SELECT 1 FROM prod_clips WHERE id=? AND status='ready'", (prev,)):
            raise HTTPException(400, "there is no song from an earlier cut to keep; write one or choose a song")
    s["music"] = {"kind": mkind, "media": music.get("media") or None,
                  "mood": str(music.get("mood") or "").strip()[:300]}
    if mkind == "song":
        m = db.one("SELECT * FROM prod_media WHERE id=? AND project_id=? AND kind='music'",
                   (s["music"]["media"], pid))
        if m is None:
            raise HTTPException(400, "choose which of your songs to cut to, or upload one")
    s["keep_sound"] = bool(settings.get("keep_sound", mkind == "none"))
    s["theme"] = (s["theme_choice"] if s["theme_choice"] != "auto" else
                  cutkinds.auto_theme(kind, s["brief"], s["pace"] if s["pace"] != "auto" else None))
    s["template"] = tdata or vtemplates.BUILTIN.get(s["theme"]) or vtemplates.BUILTIN["natural"]
    s["sfx"] = bool(settings.get("sfx", True))
    s["seed"] = int(settings.get("seed") or random.randint(1, 10 ** 6))
    if settings.get("aspect"):
        from app import editor
        editor.set_aspect(project, str(settings["aspect"]))
    if not catalogue(pid) and not db.one("SELECT 1 FROM prod_media WHERE project_id=? AND kind IN "
                                         "('video','photo') AND status!='failed'", (pid,)):
        raise HTTPException(400, "add your videos and photos first")
    if s["brief"]:
        db.run("UPDATE projects SET story=? WHERE id=? AND (story IS NULL OR story='')", (s["brief"], pid))
    return _save_cut(pid, status="queued", stage="Waiting to start", settings=s, user=user.id,
                     error=None, started=db.now(), log=[], music_clip_new=None)


def stop_cut(pid: str) -> None:
    cur = _cut_state(pid)
    if cur.get("status") not in (None, "done", "failed", "stopped"):
        _save_cut(pid, status="stopped", stage="Stopped")


def _stopped(pid: str) -> bool:
    return _cut_state(pid).get("status") == "stopped"


async def _music_for_cut(pid: str, cut: dict) -> tuple[str | None, dict | None, str | None]:
    """(audio path, beat analysis, timeline clip id) -- or Nones when there is no music."""
    s = cut["settings"]
    kind = s["music"]["kind"]
    if kind in ("none", "keep"):
        return None, None, None
    if kind == "song":
        m = db.one("SELECT * FROM prod_media WHERE id=?", (s["music"]["media"],))
        if m is None:
            raise RuntimeError("the chosen song was removed")
        while m["status"] not in ("ready", "failed"):
            _save_cut(pid, stage="Finding the song's beats")
            await asyncio.sleep(2)
            if _stopped(pid):
                return None, None, None
            m = db.one("SELECT * FROM prod_media WHERE id=?", (m["id"],))
        if m["status"] == "failed":
            raise RuntimeError(f"the song could not be read: {m['error']}")
        return m["path"], _jl(m["analysis"], {}), None
    # Write one: ACE-Step, instrumental, long enough for the cut, then find its beats. The last
    # cut's song is kept only when the person chose that ("last"; 2026-12-01 "not always, give
    # option"); "write" writes a new one.
    from app import editor
    clip_id = cut.get("music_clip") if kind == "last" else cut.get("music_clip_new")
    if not clip_id or not db.one("SELECT 1 FROM prod_clips WHERE id=?", (clip_id,)):
        project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
        from app import agent
        user = agent.load_user(cut["user"])
        if user is None:
            raise RuntimeError("the account that started this cut is no longer active")
        length = s["length"] if isinstance(s["length"], (int, float)) else recommend(pid)["length"]
        th = cutkinds.theme_of(s)
        if s.get("kind", "montage") != "montage":
            length = length * 1.25 + 8      # talking and title cards can make the film longer
        mood = s["music"]["mood"] or (th["music"] if s.get("theme_choice", "auto") != "auto" or
                                      s.get("kind", "montage") != "montage" else _mood_from(s))
        pace = s["pace"] if s["pace"] != "auto" else (th.get("pace") or "")
        bpm = {"calm": "around 85 BPM", "upbeat": "around 110 BPM", "energetic": "around 128 BPM"}.get(
            pace, "")
        style = f"{mood}, instrumental, clear steady beat, {bpm}, for a video montage, builds then " \
                f"resolves with a clean ending".replace(", ,", ",")
        clip_id = await editor.add_music(project, user, style, start_s=0.0,
                                         duration=min(240, length + 6), track="music",
                                         instrumental=True)
        # music_clip_new: this cut's own song (a restart of the cut finds it again);
        # music_clip becomes it once the cut is applied.
        _save_cut(pid, music_clip_new=clip_id)
    while True:
        # The clip picks up the finished song only when something refreshes it -- the editor
        # page did, so a cut made with the page closed (assistant, MCP) waited forever
        # (found 2026-12-01). The cut refreshes it itself.
        editor.refresh_clips(pid)
        c = db.one("SELECT * FROM prod_clips WHERE id=?", (clip_id,))
        if c is None:
            raise RuntimeError("the music was removed while being written")
        if c["status"] == "ready" and c["path"]:
            break
        if c["status"] == "failed":
            raise RuntimeError(f"the music could not be written: {c['error'] or 'unknown error'}")
        _save_cut(pid, stage="Writing music to fit (about a minute)")
        await asyncio.sleep(3)
        if _stopped(pid):
            return None, None, None
    _save_cut(pid, stage="Finding the music's beats")
    return c["path"], await _analyse_music_file(c["path"]), clip_id


def _mood_from(s: dict) -> str:
    b = (s.get("brief") or "").lower()
    for words, mood in ((("wedding", "love", "anniversary"), "warm romantic acoustic pop"),
                        (("birthday", "party", "celebrat", "festival", "diwali", "holi"),
                         "joyful festive pop"),
                        (("travel", "trip", "beach", "holiday", "vacation", "road"),
                         "uplifting summer indie pop"),
                        (("sport", "gym", "match", "race", "workout"), "driving energetic electronic"),
                        (("baby", "family", "kids", "child"), "gentle warm acoustic"),
                        (("food", "cook", "recipe"), "light playful lo-fi")):
        if any(w in b for w in words):
            return mood
    return {"calm": "calm cinematic piano and strings", "energetic": "energetic electronic pop"}.get(
        s.get("pace"), "uplifting modern pop")


PLAN_RULES = """\
You are the editor of a short highlight video cut to music from a person's own footage. You get
the song's parts (in order, with how many shots each needs) and a catalogue of usable moments
(video moments V<clip>.<n>, photos P<n>) with what is in them and their scores.

Choose, for every part, exactly the number of shots it needs, in screen order. Rules:
- Never use the same id twice. Avoid two moments that look alike next to each other (same clip
  and same subject, or photos marked same_as).
- Open with the strongest, clearest image (a hook), not a slow establishing shot, unless the
  person's brief asks for a story told in order.
- High-energy parts get movement, action, faces and close shots; calm parts get wide views,
  scenery and photos. End on a strong, calm closing image (a group, a view, a smile).
- Prefer moments with quality >= 5 and interest >= 5; use weaker ones only when nothing else
  is left. Every MUST id has to be in the cut.
- Follow the person's brief: what to focus on comes first; what they want left out never appears.
- Mix sources: spread the clips across the video; photos at most a third of the shots unless
  there is little video.
- If the footage tells events in time order (arrival, the day, the evening), keep that order
  within the video when it does not hurt the rules above.
Answer JSON: {"title": a short title for the video, "parts": [{"part": n, "ids": [...]}],
"note": one or two plain sentences to the person about the choices}."""

PLAN_SCHEMA = {"type": "object", "properties": {
    "title": {"type": "string"}, "note": {"type": "string"},
    "parts": {"type": "array", "items": {"type": "object", "properties": {
        "part": {"type": "integer"}, "ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["part", "ids"]}}}, "required": ["title", "parts", "note"]}


def _window(analysis: dict | None, length, seconds_good: float) -> tuple[float, list[dict]]:
    """How long the film is, and its parts with their energy."""
    if not analysis:
        L = float(length) if isinstance(length, (int, float)) else max(15.0, min(60.0, seconds_good * 0.6))
        n = max(1, round(L / 15))
        return L, [{"start": L * i / n, "end": L * (i + 1) / n, "energy": 0.5} for i in range(n)]
    dur = float(analysis.get("seconds") or 0)
    secs = [s for s in analysis.get("sections") or [] if s["end"] > s["start"]] or \
        [{"start": 0.0, "end": dur, "energy": 0.5}]
    if length == "song" or not isinstance(length, (int, float)) or length >= dur - 2:
        L = dur
    else:
        # End where a part of the song ends, if one ends near the length asked for; else on a
        # bar line near it (the music fades out over the last bar).
        ends = [s["end"] for s in secs if 0.88 * length <= s["end"] <= 1.15 * length]
        if ends:
            L = min(ends, key=lambda e: abs(e - length))
        else:
            dbs = analysis.get("downbeats") or analysis.get("beats") or [length]
            L = min(dbs, key=lambda t: abs(t - length)) if dbs else float(length)
    parts = []
    for s in secs:
        a, b = s["start"], min(s["end"], L)
        if b - a >= 1.0:
            parts.append({"start": a, "end": b, "energy": s.get("energy", 0.5)})
    if parts and L - parts[-1]["end"] > 0.05:
        parts[-1]["end"] = L
    return L, parts or [{"start": 0.0, "end": L, "energy": 0.5}]


def _skip_intro(analysis: dict | None, length) -> tuple[dict | None, float]:
    """A short cut of a long song starts after a near-silent intro (a flat first shot otherwise;
    the test song of 2026-11-30 opened with 9.5 s at energy 0.04)."""
    if not analysis or not isinstance(length, (int, float)):
        return analysis, 0.0
    secs = analysis.get("sections") or []
    dur = float(analysis.get("seconds") or 0)
    if len(secs) < 2 or secs[0]["energy"] >= 0.2 or secs[0]["end"] < 4 or dur - secs[0]["end"] < length * 0.9:
        return analysis, 0.0
    off = float(secs[0]["end"])
    shift = lambda xs: [round(t - off, 3) for t in xs if t >= off - 0.01]   # noqa: E731
    return ({**analysis, "seconds": round(dur - off, 3), "beats": shift(analysis.get("beats") or []),
             "downbeats": shift(analysis.get("downbeats") or []),
             "sections": [{**x, "start": round(x["start"] - off, 3), "end": round(x["end"] - off, 3)}
                          for x in secs[1:]]}, off)


def _bpc(pace: str, energy: float, beat: float) -> int:
    """Beats per cut for a part: the pace the person chose, or the music's energy."""
    if pace in PACES:
        n = PACES[pace]
        if energy > 0.7 and n > 2:
            n //= 2               # the loud parts of a song still cut a little faster
        elif energy < 0.25:
            n *= 2
    else:
        n = 2 if energy > 0.66 else 4 if energy > 0.33 else 8
    while n * beat < 0.9:
        n *= 2                    # under ~0.9 s a shot reads as a flash
    while n > 1 and n * beat > 6.5:
        n //= 2
    return max(1, n)


def _grid(analysis: dict | None, L: float) -> list[float]:
    if not analysis or not analysis.get("beats"):
        return []
    return [t for t in analysis["beats"] if t < L - 0.05]


def _slots(parts: list[dict], beats: list[float], pace: str, L: float, no_music_len: float) -> list[dict]:
    """Every cut point, on the beat. Without music: every few seconds, by pace."""
    out = []
    if not beats:
        step = {"calm": 4.5, "upbeat": 3.0, "energetic": 2.0}.get(pace, 3.0)
        for i, p in enumerate(parts):
            n = max(1, round((p["end"] - p["start"]) / step))
            for k in range(n):
                a = p["start"] + (p["end"] - p["start"]) * k / n
                b = p["start"] + (p["end"] - p["start"]) * (k + 1) / n
                out.append({"part": i, "start": a, "end": b, "beats": 0})
        return out
    beat = (beats[-1] - beats[0]) / max(1, len(beats) - 1)
    for i, p in enumerate(parts):
        inside = [t for t in beats if p["start"] - 0.01 <= t < p["end"] - 0.05]
        n = _bpc(pace, p["energy"], beat)
        marks = [p["start"]] + inside[n::n] if inside else [p["start"]]
        marks = [m for m in marks if m < p["end"] - 0.4] + [p["end"]]
        if len(marks) > 2 and marks[-1] - marks[-2] < 0.9:
            del marks[-2]           # a sliver at the end of a part joins the shot before it
        for a, b in zip(marks[:-1], marks[1:]):
            if b - a > 0.3:
                out.append({"part": i, "start": a, "end": b, "beats": n})
    return out


def _fallback_plan(items: list[dict], counts: list[int], energies: list[float], seed: int) -> list[list[str]]:
    """No model answer: highest score first, energy-matched, never the same clip twice in a row."""
    rnd = random.Random(seed)
    left = sorted(items, key=lambda x: (-x["must"], -x["score"] - rnd.random() * 0.8))
    plan, last = [], None
    for n, e in zip(counts, energies):
        ids = []
        for _ in range(n):
            pool = [x for x in left if x["media"] != last] or left
            if not pool:
                break
            pick = max(pool[:12], key=lambda x: x["score"] + (x.get("motion", 0) * 0.3 if e > 0.6 else
                                                              (1.0 if x["kind"] == "photo" else 0)))
            left.remove(pick)
            ids.append(pick["id"])
            last = pick["media"]
        plan.append(ids)
    return plan


async def _plan(pid: str, cut: dict, items: list[dict], parts: list[dict], counts: list[int]) -> tuple[list[list[str]], str, str]:
    from app import agent
    s = cut["settings"]
    pool = sorted(items, key=lambda x: (-x["must"], -x["score"]))[:140]
    lines = []
    for x in pool:
        bits = [x["id"], "photo" if x["kind"] == "photo" else f"{x['seconds']:.1f}s",
                x.get("shot") or "?", f"q{x['quality']} i{x['interest']}"]
        if x.get("must"):
            bits.append("MUST")
        if x.get("same_as"):
            bits.append(f"same_as P{x['same_as']}")
        if x["kind"] == "video" and x.get("motion", 0) > 3:
            bits.append("moving")
        lines.append(" | ".join(bits) + f" | {x.get('what') or '(not described)'}"
                     + (f" | people: {x['who']}" if x.get("who") and x["who"] != "nobody" else "")
                     + (f" | problems: {', '.join(x['problems'])}" if x.get("problems") else ""))
    part_lines = "\n".join(f"part {i + 1}: {fmt_t(p['start'])}-{fmt_t(p['end'])}, energy "
                           f"{'high' if p['energy'] > 0.66 else 'medium' if p['energy'] > 0.33 else 'low'}"
                           f", needs {n} shots" for i, (p, n) in enumerate(zip(parts, counts)))
    user = (f"The person's brief: {s['brief'] or '(none: make the best highlight video of it)'}\n\n"
            f"Song parts:\n{part_lines}\n\nCatalogue ({len(pool)} items):\n" + "\n".join(lines))
    agent.use_planner_of(cut["user"])
    turn = agent.GpuTurn(None, say=lambda t: _save_cut(pid, stage=f"Planning: {t}"), urgent=False)
    try:
        await turn.acquire()
        _save_cut(pid, stage="Planning the cut")
        out = await _see(turn, [{"role": "system", "content": PLAN_RULES},
                                {"role": "user", "content": user}], PLAN_SCHEMA, num_predict=3000)
    finally:
        await turn.release()
    known = {x["id"] for x in items}
    plan, used = [], set()
    by_part = {int(p.get("part", 0)): p.get("ids") or [] for p in out.get("parts") or []
               if isinstance(p, dict)}
    for i in range(len(parts)):
        ids = []
        for x in by_part.get(i + 1, []):
            x = str(x).strip().upper()
            if x in known and x not in used:
                ids.append(x)
                used.add(x)
        plan.append(ids)
    if not any(plan):
        raise RuntimeError("the planner chose nothing usable")
    return plan, str(out.get("title") or "")[:80], str(out.get("note") or "")[:600]


def _fill(plan: list[list[str]], counts: list[int], items: list[dict]) -> list[list[str]]:
    """A part the planner left EMPTY gets the best of what is left (never what it under-filled:
    leaving a moment out is a choice -- 2026-11-30, a brief about "our podcast day" got the
    horse and the charts back when the gaps were topped up). Under-filled parts get fewer,
    longer shots instead (_reslot)."""
    used = {x for p in plan for x in p}
    left = sorted([x for x in items if x["id"] not in used and x["score"] >= 6], key=lambda x: -x["score"])
    for i, n in enumerate(counts):
        if plan[i]:
            continue
        while len(plan[i]) < n and left:
            last = plan[i][-1] if plan[i] else None
            lm = next((x["media"] for x in items if x["id"] == last), None)
            pick = next((x for x in left if x["media"] != lm), left[0])
            left.remove(pick)
            plan[i].append(pick["id"])
    return plan


def _reslot(slots: list[dict], plan: list[list[str]]) -> list[dict]:
    """Merge each part's beat slots into as many shots as it has picks, on beat boundaries."""
    out = []
    for i in sorted({x["part"] for x in slots}):
        ps = [x for x in slots if x["part"] == i]
        n = len(plan[i]) if i < len(plan) else 0
        if n <= 0 or n >= len(ps):
            out += ps
            continue
        cuts = [round(k * len(ps) / n) for k in range(n + 1)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            out.append({"part": i, "start": ps[a]["start"], "end": ps[b - 1]["end"],
                        "beats": sum(x["beats"] for x in ps[a:b])})
    return out


def _lay_out(plan: list[list[str]], slots: list[dict], items: list[dict], beats: list[float]) -> list[dict]:
    """Each chosen moment onto its slot: in/out inside the moment, centred on its best part. A
    moment shorter than its slot takes fewer beats, and the next shot starts earlier on a beat;
    nothing is repeated to fill time (BCut: a repeat reads as a loop)."""
    by_id = {x["id"]: x for x in items}
    queue = [(i, x) for i, ids in enumerate(plan) for x in ids]
    shots, t, moves = [], 0.0, ["in", "left", "out", "right"]
    by_part: dict[int, list[str]] = {}
    for i, x in queue:
        by_part.setdefault(i, []).append(x)
    for i in sorted(by_part):
        part_slots = [s for s in slots if s["part"] == i]
        if not part_slots:
            continue
        end = part_slots[-1]["end"]
        wanted = [by_id[x] for x in by_part[i] if x in by_id]
        lens = [s["end"] - s["start"] for s in part_slots]
        for k, it in enumerate(wanted):
            if t >= end - 0.3:
                break
            slot_len = lens[k] if k < len(lens) else lens[-1]
            last = k == len(wanted) - 1 or k == len(lens) - 1
            d = (end - t) if last else slot_len
            if it["kind"] == "video":
                room = it["to"] - it["from"]
                if d > room:
                    d = room
                    if beats:            # end on the last beat that fits
                        fits = [b for b in beats if t + 0.5 < b <= t + room + 0.02]
                        if fits:
                            d = fits[-1] - t
                c = (it["best_from"] + it["best_to"]) / 2
                a = max(it["from"], min(c - d * 0.45, it["to"] - d))
                shots.append({"item": it, "in": round(a, 3), "out": round(a + d, 3), "start": t,
                              "seconds": round(d, 3), "part": i})
            else:
                shots.append({"item": it, "in": 0, "out": 0, "start": t, "seconds": round(d, 3),
                              "part": i, "move": moves[len(shots) % len(moves)]})
            t += d
            if k == len(wanted) - 1 and t < end - 0.3 and shots:
                # Ran out of footage for this part: the last shot stretches if it can.
                s = shots[-1]
                more = end - t
                if s["item"]["kind"] == "photo":
                    s["seconds"] = round(s["seconds"] + more, 3)
                    t = end
                else:
                    room = s["item"]["to"] - s["out"]
                    add = max(0.0, min(more, room))
                    s["out"] = round(s["out"] + add, 3)
                    s["seconds"] = round(s["seconds"] + add, 3)
                    t += add
    return shots


def framing(item: dict, W: int, H: int, kind: str | None = None) -> dict:
    """How a picture fills the film's shape: cropped around its subject, or shown whole over a
    blurred copy of itself when the subjects would not fit (2026-11-30: centre-cropping a
    landscape two-shot to 9:16 left only the empty table between the two hosts)."""
    w, h = item.get("w") or 0, item.get("h") or 0
    c = item.get("center")
    c = 50 if c is None else c
    if not w or not h:
        return {"x": c, "fit": False}
    keep = (W / H) / (w / h)            # the share of the width a fill-crop keeps (<1: narrower)
    if keep < 1:
        spread = item.get("spread")
        # One person spans ~45% of a landscape frame and crops well around the face; two
        # people at either side (~90%) do not fit a 9:16 crop (keeps 32%) and are shown whole.
        fit = spread is not None and spread / 100 > keep * 1.6
        if fit and kind in ("recipe", "travel") and spread <= 85:
            return {"x": c, "fit": True, "z": 1.35}
        if fit and kind == "product" and spread <= 85:
            # A product held in two hands spans the frame, but the product is what sells: shown
            # whole it was a small object in a big blur (2026-12-01 test cut); zoomed 1.55x it
            # fills the frame and loses only the edges of the hands.
            return {"x": c, "fit": True, "z": 1.55}
        return {"x": c, "fit": bool(fit)}
    return {"x": 50, "fit": (1 / keep) < 0.6}   # a tall picture in a wide film: show it whole


def _vf_frame(fr: dict, W: int, H: int) -> str:
    """The filter that puts a picture into W x H by a framing() decision."""
    if fr.get("fit"):
        z = max(1.0, min(2.5, float(fr.get("z") or 1.0)))
        fg = f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg]"
        if z > 1.0:
            x = max(0, min(100, int(fr.get("x", 50)))) / 100
            fg = (f"[b]scale=trunc({W}*{z:.3f}/2)*2:trunc({H}*{z:.3f}/2)*2:force_original_aspect_ratio=decrease,"
                  f"crop='min(iw,{W})':'min(ih,{H})':x='max(0,min(iw-ow,iw*{x:.2f}-ow/2))':y='(ih-oh)/2'[fg]")
        return (f"split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
                f"boxblur=24:2,eq=brightness=-0.06[bg];{fg};[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1")
    x = max(0, min(100, int(fr.get("x", 50)))) / 100
    return (f"scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H}:x='max(0,min(iw-ow,iw*{x:.2f}-ow/2))':y='(ih-oh)/2',setsar=1")


def _part_names(parts: list[dict]) -> list[str]:
    if len(parts) == 1:
        return ["The cut"]
    peak = max(range(len(parts)), key=lambda i: parts[i]["energy"])
    names = []
    for i, p in enumerate(parts):
        if i == 0:
            names.append("Opening")
        elif i == len(parts) - 1:
            names.append("Ending")
        elif i == peak:
            names.append("Peak")
        else:
            names.append("Build" if p["energy"] >= 0.5 else "Breather")
    return names


def _moment_thumb(media_row, it: dict) -> str | None:
    if it["kind"] != "video":
        return media_row["thumb"]
    k = it.get("moment") if it.get("talk") else int(str(it["id"]).split(".")[1])
    mo = next((x for x in _jl(media_row["analysis"], {}).get("moments") or [] if x["k"] == k), {})
    return mo.get("thumb") or media_row["thumb"]


def _apply(pid: str, cut: dict, laid: list[dict], parts: list[dict], music: tuple, L: float,
           title: str, music_off: float = 0.0) -> None:
    """Replace the production's scenes and shots with the cut; the song goes on the music lane."""
    from app import editor
    path, analysis, clip_id = music
    s = cut["settings"]
    th = cutkinds.theme_of(s)
    old_assets = [r["asset_id"] for r in db.query("SELECT asset_id FROM shots WHERE project_id=?", (pid,))
                  if r["asset_id"]]
    for r in db.query("SELECT id FROM shots WHERE project_id=?", (pid,)):
        # every render of the old shots: each template tried, previews, caption scripts
        for d in (cfg.outputs_dir / pid, cfg.outputs_dir / pid / "tpreview"):
            for f in d.glob(f"footage_{r['id']}*") if d.exists() else []:
                f.unlink(missing_ok=True)
    db.run("DELETE FROM shots WHERE project_id=?", (pid,))
    db.run("DELETE FROM prod_scenes WHERE project_id=?", (pid,))
    for a in old_assets:
        # The picture files belong to the footage (its thumbnails); only the rows go.
        db.run("DELETE FROM assets WHERE id=? AND orig_name LIKE 'footage-%'", (a,))
    names = [p.get("name") for p in parts] if all(p.get("name") for p in parts) else _part_names(parts)
    scene_ids = []
    for i, p in enumerate(parts):
        summary = p.get("summary") or f"Song part {i + 1}, energy {p['energy']:.2f}"
        scene_ids.append(editor._new_scene(pid, f"{names[i]} · {fmt_t(p['start'])}–{fmt_t(p['end'])}",
                                           summary, i))
    media = {r["id"]: r for r in db.query("SELECT * FROM prod_media WHERE project_id=?", (pid,))}
    now = db.now()
    W, H = export_size(db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,))))
    fade_in, fade_out = th.get("fade", (0.0, 0.6))
    for n, sh in enumerate(laid):
        it = sh["item"]
        m = media[it["media"]]
        pic = _moment_thumb(m, it)
        asset_id = None
        if pic and Path(pic).exists():
            asset_id = db.new_id("ast")
            db.run("INSERT INTO assets (id, project_id, kind, idx, path, orig_name, mime, created_at) "
                   "VALUES (?,?,?,?,?,?,?,?)", (asset_id, pid, "image", 1000 + n, pic,
                                                f"footage-{it['id']}.jpg", "image/jpeg", now))
        talk = bool(sh.get("talk") or it.get("talk"))
        opts = {"media": m["id"], "item": it["id"], "in": sh["in"], "out": sh["out"],
                "sound": (bool(s.get("keep_sound")) or talk) and it["kind"] == "video",
                "why": it.get("what") or "", "score": it["score"]}
        if talk:
            opts["talk"] = True
            if s.get("subtitles", True) and it.get("lines"):
                # Subtitles in the SHOT's time (the piece may start a little later in the shot).
                off = sh["in"] - it["from"]
                opts["subs"] = [{"from": round(x["from"] - off, 2), "to": round(x["to"] - off, 2),
                                 "text": x["text"]} for x in it["lines"]
                                if x["to"] - off > 0.2 and x["from"] - off < sh["seconds"] - 0.2]
        if sh.get("speed", 1.0) > 1.01:
            opts["speed"] = sh["speed"]
            opts["sound"] = False
        if sh.get("caption"):
            opts["caption"] = sh["caption"]
        if sh.get("dim"):
            opts["dim"] = sh["dim"]
        if sh.get("stamp"):
            opts["stamp"] = sh["stamp"]
        if sh.get("tin") and sh["tin"] != "cut":
            opts["tin"] = sh["tin"]
        if sh.get("tout") and sh["tout"] != "cut":
            opts["tout"] = sh["tout"]
        if n == 0 and fade_in:
            opts["fade_in"] = fade_in
        if n == len(laid) - 1:
            fo = max(fade_out, 1.2 if sh.get("seg") in ("outro", "finish") else 0.0)
            if fo:
                opts["fade_out"] = fo
        if it["kind"] == "photo":
            opts["move"] = sh.get("move", "in")
        opts["frame"] = {**framing(it, W, H, s.get("kind")), "for": f"{W}x{H}"}
        title_ = ((sh.get("caption") or {}).get("text") or it.get("what") or m["name"]).split("\n")[0][:70]
        db.run("INSERT INTO shots (id, project_id, idx, title, prompt, seconds, asset_id, status, "
               "scene_id, make, opts) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
               (db.new_id("sht"), pid, n, title_, it.get("says") or it.get("what") or "", sh["seconds"],
                asset_id, "pending", scene_ids[sh["part"]], "footage" if it["kind"] == "video" else "photo",
                json.dumps(opts)))
    editor._renumber(pid)
    # The music: on the music lane for the length of the film, fading out; a film longer than
    # the song (a 5-minute vlog on a 4-minute song) gets the song again, faded in over its end.
    for c in db.query("SELECT id FROM prod_clips WHERE project_id=? AND track='music' AND "
                      "name LIKE '♫ %'", (pid,)):
        if c["id"] != clip_id:
            db.run("DELETE FROM prod_clips WHERE id=?", (c["id"],))
    if path:
        src_len = float((analysis or {}).get("seconds") or L)
        first = min(L, src_len)
        if clip_id:
            name = ("♫ " + (s["music"]["mood"] or "Music for the cut"))[:120]
            db.run("UPDATE prod_clips SET name=?, start_s=0, trim_s=?, duration_s=?, fade_out=1.5, "
                   "gain_db=0 WHERE id=?", (name, round(music_off, 3), round(first, 3), clip_id))
        else:
            name = ("♫ " + (media.get(s["music"]["media"], {"name": "Your song"})["name"]))[:120]
            cid = editor._insert_clip(pid, "music", name=name, source_kind="upload", path=path,
                                      start_s=0.0, duration_s=round(first, 3),
                                      source_s=float((analysis or {}).get("seconds") or L) + music_off)
            db.run("UPDATE prod_clips SET fade_out=1.5, trim_s=? WHERE id=?", (round(music_off, 3), cid))
        at = first
        while L - at > 1.0 and src_len > 8:
            start = max(0.0, at - 2.0)
            dur = min(src_len, L - start)
            cid = editor._insert_clip(pid, "music", name=(name + " (again)")[:120], source_kind="upload",
                                      path=path, start_s=round(start, 3), duration_s=round(dur, 3),
                                      source_s=src_len + music_off)
            db.run("UPDATE prod_clips SET fade_in=2.0, fade_out=1.5, trim_s=? WHERE id=?",
                   (round(music_off, 3), cid))
            at = start + dur
    if title:
        db.run("UPDATE projects SET title=? WHERE id=? AND title IN ('Untitled production', '')",
               (title, pid))
    editor._touch(pid)


def _montage_look(laid: list[dict], parts: list[dict], th: dict, title: str, items: list[dict]) -> None:
    """A theme on a music montage: transitions where the song changes part (a zoom punch on a
    loud part for Energetic), the title over the opening shot for the story-telling looks, and a
    camcorder date stamp for Nostalgic. The moments chosen are not touched."""
    for k, sh in enumerate(laid):
        new_part = k > 0 and laid[k - 1]["part"] != sh["part"]
        tin = th.get("part_tin", "cut") if new_part else th.get("tin", "cut")
        if new_part and th.get("drop") and parts[sh["part"]]["energy"] > 0.66:
            tin = th["drop"]
        sh["tin"] = tin
    for k, sh in enumerate(laid[:-1]):
        sh["tout"] = laid[k + 1]["tin"] if laid[k + 1]["tin"] in ("dip", "flash_soft") else "cut"
    if title and laid and th["key"] in ("cinematic", "dreamy", "nostalgic", "adventure"):
        laid[0]["caption"] = {"text": title, "style": "title"}
    if th.get("datestamp"):
        from datetime import datetime
        for sh in laid:
            t = sh["item"].get("taken")
            if t:
                try:
                    sh["stamp"] = datetime.fromisoformat(t).strftime("%b %d %Y").upper()
                except ValueError:
                    pass


async def _run_structured(pid: str, cut: dict, items: list[dict], music: tuple) -> None:
    """A product video, recipe or travel vlog: slots in a fixed order (cutkinds.plan_spec), the
    thinking model fills them, code repairs and times them, cuts land on the beat."""
    from app import agent
    s = cut["settings"]
    kind, ans = s["kind"], s.get("answers") or {}
    th = cutkinds.theme_of(s)
    L = float(s["length"]) if isinstance(s["length"], (int, float)) else float(cutkinds.KINDS[kind]["length"])
    path, analysis, clip_id = music
    analysis, music_off = _skip_intro(analysis, L)
    beats = list((analysis or {}).get("beats") or [])
    keep_talk = bool(s.get("keep_talk")) and any(x.get("talk") for x in items)
    if not s.get("keep_talk"):
        items = [x for x in items if not x.get("talk")]
    spec = cutkinds.plan_spec(kind, ans, L, items, keep_talk)
    groups = cutkinds.travel_groups(items) if kind == "travel" else None
    system, user = cutkinds.prompt_for(kind, ans, s.get("brief") or "", spec, items, groups, keep_talk)
    schema = cutkinds.schema_for(kind, spec, groups)
    out, note = {}, ""
    _save_cut(pid, status="planning", stage="Planning the cut")
    agent.use_planner_of(cut["user"])
    turn = agent.GpuTurn(None, say=lambda t: _save_cut(pid, stage=f"Planning: {t}"), urgent=False)
    try:
        await turn.acquire()
        _save_cut(pid, stage="Planning the cut")
        out = await _see(turn, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                         schema, num_predict=3500)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("%s planner failed for %s (%s); choosing by roles and scores", kind, pid, exc)
        note = "The planning model was unavailable, so the shots were chosen by what is in them and their scores."
    finally:
        await turn.release()
    if _stopped(pid):
        return
    shots, fixes = cutkinds.shots_from_answer(kind, ans, out or {}, spec, items, groups, keep_talk, th)
    if not shots:
        raise RuntimeError("no shots could be chosen from this footage")
    laid = cutkinds.lay(kind, shots, spec, items, beats, th, speedups=(kind == "recipe"))
    # Scenes: one per part of the video (Hook, Feature 1, Step 2, Day 1 · Kyoto ...).
    parts: list[dict] = []
    for sh in laid:
        if not parts or parts[-1]["name"] != sh["part"]:
            parts.append({"name": sh["part"], "start": sh["start"], "end": sh["start"] + sh["seconds"],
                          "energy": 0.5, "summary": sh["seg"]})
        parts[-1]["end"] = sh["start"] + sh["seconds"]
        sh["part"] = len(parts) - 1
    film = laid[-1]["start"] + laid[-1]["seconds"]
    title = str(out.get("title") or "")[:80] if out else ""
    title = {"product": ans.get("name"), "recipe": ans.get("dish"), "travel": ans.get("title")}.get(kind) or title
    _save_cut(pid, status="applying", stage="Putting the shots in the editor")
    _apply(pid, cut, laid, parts, (path, analysis, clip_id), film, title, music_off)
    used = len({sh["item"]["media"] for sh in laid})
    talk_n = sum(1 for sh in laid if sh.get("talk"))
    sped = sum(1 for sh in laid if sh.get("speed", 1) > 1.01)
    summary = (f"{cutkinds.KINDS[kind]['name']}: {len(laid)} shots from {used} of your files, {film:.0f} s"
               + (f", {talk_n} with your talking" if talk_n else "")
               + (f", {sped} sped up" if sped else "")
               + (f", cut on the beat of {analysis.get('bpm', 0):.0f} BPM music" if analysis else ""))
    note = (note or str((out or {}).get("note") or "")[:500]).strip()
    if fixes:
        log.info("%s cut for %s: repaired %s", kind, pid, "; ".join(fixes))
    if clip_id:
        _save_cut(pid, music_clip=clip_id)
    _save_cut(pid, beats=[round(b, 3) for b in beats if b < film][:2000], **_music_map(analysis, film))
    apply_template(pid, s.get("template") or vtemplates.BUILTIN.get(s.get("theme")) or vtemplates.BUILTIN["natural"])
    _save_cut(pid, status="done", stage="Done", summary=summary, note=note, film_s=round(film, 2),
              beats=[round(b, 3) for b in beats if b < film][:2000], parts=[{k: p[k] for k in ("name", "start", "end", "energy")} for p in parts],
              title=title, fixes=fixes)
    log.info("cut for %s: %s", pid, summary)


async def _run_cut(pid: str) -> None:
    cut = _cut_state(pid)
    try:
        _save_cut(pid, status="music", stage="Getting the music ready")
        music = await _music_for_cut(pid, cut)
        if _stopped(pid):
            return
        analysis = music[1]
        # Wait for the footage to be watched (each file is ready, failed, or still coming).
        while True:
            rows = db.query("SELECT status FROM prod_media WHERE project_id=? AND kind IN ('video','photo')",
                            (pid,))
            waiting = [r for r in rows if r["status"] in ("preparing", "analysing", "watching")]
            if not waiting:
                break
            _save_cut(pid, status="watching", stage=f"Watching your footage: {len(rows) - len(waiting)} "
                                                    f"of {len(rows)} ready")
            await asyncio.sleep(3)
            if _stopped(pid):
                return
        if (cut.get("settings") or {}).get("keep_talk"):
            # Talk is cut whole and kept with its own sound, so the listening must be finished.
            while True:
                n = speech_pending(pid)
                if not n:
                    break
                _save_cut(pid, status="watching", stage=f"Listening for talking in your clips: {n} to go "
                                                        "(about twice each clip's length)")
                await asyncio.sleep(3)
                if _stopped(pid):
                    return
        items = catalogue(pid)
        if not items:
            raise RuntimeError("none of the footage could be used: every file failed or is left out")
        cut = _cut_state(pid)
        s = cut["settings"]
        if s.get("kind", "montage") != "montage":
            await _run_structured(pid, cut, items, music)
            return
        items = montage_items(items)
        if not items:
            raise RuntimeError("none of the footage could be used: every file failed or is left out")
        rec = recommend(pid)
        th = cutkinds.theme_of(s)
        length = s["length"] if s["length"] != "auto" else rec["length"]
        analysis, music_off = _skip_intro(analysis, length)
        L, parts = _window(analysis, length, rec["seconds_good"])
        beats = _grid(analysis, L)
        pace = s["pace"] if s["pace"] != "auto" else (
            th["pace"] if s.get("theme_choice", "auto") != "auto" and th.get("pace") else
            "auto" if analysis else rec["pace"])
        slots = _slots(parts, beats, pace, L, L)
        counts = [sum(1 for x in slots if x["part"] == i) for i in range(len(parts))]
        # Never ask for more shots than there is distinct footage (BCut: repeats).
        avail = len(items)
        while sum(counts) > avail and len(slots) > len(parts):
            pace = {"energetic": "upbeat", "upbeat": "calm", "auto": "calm"}.get(pace, "calm")
            slots = _slots(parts, beats, pace if pace in PACES else "calm", L, L)
            new = [sum(1 for x in slots if x["part"] == i) for i in range(len(parts))]
            if new == counts:
                break
            counts = new
        _save_cut(pid, status="planning", stage="Planning the cut")
        title, note = "", ""
        try:
            plan, title, note = await _plan(pid, cut, items, parts, counts)
        except Exception as exc:                               # noqa: BLE001
            log.warning("cut planner failed for %s (%s); choosing by score", pid, exc)
            plan = _fallback_plan(items, counts, [p["energy"] for p in parts], s["seed"])
            note = "The planning model was unavailable, so the moments were chosen by their scores."
        plan = _fill(plan, counts, items)
        if _stopped(pid):
            return
        slots = _reslot(slots, plan)
        laid = _lay_out(plan, slots, items, beats)
        if not laid:
            raise RuntimeError("no shots could be laid out")
        film = laid[-1]["start"] + laid[-1]["seconds"]
        _montage_look(laid, parts, th, title, items)
        _save_cut(pid, status="applying", stage="Putting the shots in the editor")
        _apply(pid, cut, laid, parts, music, film, title, music_off)
        used = len({sh["item"]["media"] for sh in laid})
        summary = (f"{len(laid)} shots from {used} of your files, {film:.0f} s"
                   + (f", cut on the beat of {analysis.get('bpm', 0):.0f} BPM music" if analysis else ""))
        if music[2]:
            _save_cut(pid, music_clip=music[2])
        _save_cut(pid, beats=[round(b, 3) for b in beats][:2000], **_music_map(analysis, film))
        apply_template(pid, s.get("template") or vtemplates.BUILTIN.get(s.get("theme")) or vtemplates.BUILTIN["natural"])
        _save_cut(pid, status="done", stage="Done", summary=summary, note=note, film_s=round(film, 2),
                  beats=[round(b, 3) for b in beats][:2000], parts=parts, title=title)
        log.info("cut for %s: %s", pid, summary)
    except Exception as exc:                                   # noqa: BLE001
        log.exception("cut for %s failed", pid)
        _save_cut(pid, status="failed", stage="Stopped by an error", error=str(exc)[:400])
    finally:
        _busy.discard("cut:" + pid)


# =========================================================================== conform (CPU)

EXPORT_SIZES = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080), "2.39:1": (1920, 1080)}


def export_size(params: dict) -> tuple[int, int]:
    from app import editor
    return EXPORT_SIZES.get(editor.aspect_of(params), (1080, 1920))


def has_footage(pid: str) -> bool:
    return bool(db.one("SELECT 1 FROM shots WHERE project_id=? AND make IN ('footage','photo') LIMIT 1",
                       (pid,)))


FONTS_DIR = Path(__file__).parent / "fonts"


def _look_vf(pid: str, shot, o: dict, secs: float, W: int, H: int, t: dict | None = None,
             fps: int = 24, tag: str = "") -> tuple[str, Path | None]:
    """The template's grade, the shot's effects and transitions and its text, as one filter tail
    (at W x H). Effects: vtemplates.shot_filters; text: cutkinds.ass_for_shot."""
    t = t or _cut_template(pid)
    th = vtemplates.theme_dict(t)
    f = []
    if th.get("grade"):
        f.append(th["grade"])
    if o.get("dim"):
        f.append(f"eq=brightness=-{min(0.5, float(o['dim'])) * 0.35:.3f}:saturation=0.85")
    fx = {"fx": o.get("fx") or [], "tin": o.get("tin", "cut"), "tout": o.get("tout", "cut")}
    motion, timed, _ = vtemplates.shot_filters(fx, secs, W, H, t.get("overlays") or {}, fps)
    if motion:
        f.append(motion)
    if timed:
        f.append(timed)
    fi, fo = float(o.get("fade_in") or 0), float(o.get("fade_out") or 0)
    if fi:
        f.append(f"fade=t=in:st=0:d={min(fi, secs / 2):.2f}")
    if fo:
        d = min(fo, secs / 2)
        f.append(f"fade=t=out:st={max(0.0, secs - d):.3f}:d={d:.2f}")
    ass_path = None
    cap = o.get("caption") if (o.get("caption") or {}).get("text") else None
    subs = o.get("subs") if o.get("subs_on", True) else None
    stamp = o.get("stamp")
    script = cutkinds.ass_for_shot(cap, subs, secs, W, H, th)
    if stamp:
        extra = cutkinds.ass_for_shot({"text": stamp, "style": "date"}, None, secs, W, H, th)
        if script is None:
            script = extra
        else:
            script += extra.split("[Events]", 1)[1].split("\n", 2)[2]
    if script:
        ass_path = cfg.outputs_dir / pid / f"footage_{shot['id']}{tag}.ass"
        ass_path.parent.mkdir(parents=True, exist_ok=True)
        ass_path.write_text(script, encoding="utf8")
        f.append(f"ass=filename='{ass_path}':fontsdir='{FONTS_DIR}'")
    return ",".join(x for x in f if x), ass_path


def _conform(pid: str, shot, W: int, H: int, opts: dict | None = None, template: dict | None = None,
             fps: int = 24, preview: bool = False) -> Path:
    o = dict(opts if opts is not None else _jl(shot["opts"], {}))
    m = db.one("SELECT * FROM prod_media WHERE id=?", (o.get("media"),))
    if m is None:
        raise RuntimeError("the footage for this shot was removed")
    t = template or _cut_template(pid)
    secs = max(0.3, float(shot["seconds"] or 1))
    fr = o.get("frame") or {}
    if fr.get("for") != f"{W}x{H}" and not fr.get("mine"):
        # Made for another shape (or before framing existed): decide again for this one.
        it = next((x for x in catalogue(pid) if x["id"] == o.get("item")), None)
        fr = {**framing(it or {}, W, H, (_cut_state(pid).get("settings") or {}).get("kind")), "for": f"{W}x{H}"}
        o["frame"] = fr
        if opts is None and not preview:
            db.run("UPDATE shots SET opts=?, seconds=seconds WHERE id=?", (json.dumps(o), shot["id"]))
    # Each shot's render is kept per template (and per everything else that shows), so trying a
    # template again, or going back to the last one, costs nothing.
    key = _render_key(o, t, W, H, fps)
    d = cfg.outputs_dir / pid / ("tpreview" if preview else "")
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"footage_{shot['id']}_{key}.mp4"
    if out.exists() and out.stat().st_size > 1000:
        return out
    tmp = out.with_suffix(".part.mp4")
    look, ass_path = _look_vf(pid, shot, o, secs, W, H, t, fps, tag=f"_{key}")
    look = ("," + look) if look else ""
    enc = (["-c:v", "libx264", "-preset", "ultrafast", "-crf", "30"] if preview else
           ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"])
    if shot["make"] == "photo":
        frames = max(2, int(round(secs * fps)))
        move = o.get("move") or "in"
        z = {"in": f"1+0.12*on/{frames}", "out": f"1.12-0.12*on/{frames}"}.get(move, "1.08")
        x = {"left": f"(iw-iw/zoom)*(1-on/{frames})", "right": f"(iw-iw/zoom)*on/{frames}"}.get(
            move, "(iw-iw/zoom)/2")
        vf = (f"{_vf_frame(fr, W * 2, H * 2)},"
              f"zoompan=z='{z}':x='{x}':y='(ih-ih/zoom)/2':d={frames}:s={W}x{H}:fps={fps},setsar=1"
              f"{look},format=yuv420p")
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", m["proxy"] or m["path"], "-f", "lavfi", "-t",
               f"{secs:.3f}", "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex", f"[0:v]{vf}[v]",
               "-frames:v", str(frames), "-map", "[v]", "-map", "1:a", "-c:a", "aac", "-shortest"]
    else:
        info = _jl(m["info"], {})
        start = max(0.0, float(o.get("in") or 0))
        speed = max(1.0, min(8.0, float(o.get("speed") or 1.0)))
        fxd = {"fx": o.get("fx") or []}
        _, _, freeze = vtemplates.shot_filters(fxd, secs, W, H, {}, fps)
        # Speed ramp (Velocity): slow, then racing into the cut. Needs more footage than the shot
        # lasts; without it the shot plays as it is.
        ramp = vtemplates.ramp_plan(fxd) and speed == 1.0
        src_ramp = secs * (0.65 * 0.7 + 0.35 * 2.4)
        if ramp:
            it = next((x for x in catalogue(pid) if x["id"] == o.get("item")), None)
            room = ((it or {}).get("take_to") or (it or {}).get("to") or 0) - start
            ramp = room >= src_ramp and not o.get("talk")
        play = secs - freeze
        src = src_ramp if ramp else play * speed
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{src:.3f}", "-i",
               m["proxy"] if preview and m["proxy"] else m["path"]]
        silent = not info.get("audio") or speed > 1.01 or ramp
        if silent:
            cmd += ["-f", "lavfi", "-t", f"{secs:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        tone = "" if preview else _tone(info)
        if ramp:
            a1 = secs * 0.65 * 0.7
            head = (f"[0:v]{tone}split[ra][rb];[ra]trim=0:{a1:.3f},setpts=(PTS-STARTPTS)/0.7[r1];"
                    f"[rb]trim={a1:.3f}:{src_ramp:.3f},setpts=(PTS-STARTPTS)/2.4[r2];[r1][r2]concat=n=2:v=1:a=0,")
        else:
            sp = f"setpts=(PTS-STARTPTS)/{speed:.4f}," if speed > 1.01 else ""
            head = f"[0:v]{tone}{sp}"
        hold = f",tpad=stop_mode=clone:stop_duration={freeze:.3f}" if freeze > 0 else ""
        vf = f"{head}{_vf_frame(fr, W, H)},fps={fps}{hold}{look},format=yuv420p"
        cmd += ["-filter_complex", f"{vf}[v]", "-map", "[v]",
                "-map", "1:a" if silent else "0:a", "-c:a", "aac", "-ar", "48000", "-ac", "2"]
        if freeze > 0 and not silent:
            cmd += ["-af", f"apad=pad_dur={freeze:.3f}"]
    cmd += [*enc, "-movflags", "+faststart", "-t", f"{secs:.3f}", str(tmp)]
    r = _run(cmd, 900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace")[-400:])
    tmp.replace(out)
    return out


def conform_now(pid: str, shot) -> Path:
    """Used by the export (and render.py) when a footage shot has no up-to-date clip."""
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    W, H = export_size(db.params_of(project))
    out = _conform(pid, shot, W, H)
    db.run("UPDATE shots SET status='done', clip_path=?, error=NULL WHERE id=?", (str(out), shot["id"]))
    return out


async def _conform_one(sid: str) -> None:
    try:
        async with _conform_sem:
            s = db.one("SELECT * FROM shots WHERE id=?", (sid,))
            if s is None or s["make"] not in FOOTAGE_MAKES:
                return
            await asyncio.to_thread(conform_now, s["project_id"], s)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("conforming shot %s failed: %s", sid, exc)
        db.run("UPDATE shots SET status='failed', error=? WHERE id=?", (str(exc)[:300], sid))
    finally:
        _busy.discard(sid)


def set_source(project, shot_id: str, b: dict) -> None:
    """The person (or the assistant) changes which part of the footage a shot shows."""
    from app import editor
    pid = project["id"]
    s = db.one("SELECT * FROM shots WHERE id=? AND project_id=?", (shot_id, pid))
    if s is None or s["make"] not in FOOTAGE_MAKES:
        raise HTTPException(404, "no footage shot by that id")
    o = _jl(s["opts"], {})
    before = editor.timings(pid)
    secs = float(s["seconds"] or 1)
    if b.get("item"):
        it = next((x for x in catalogue(pid) if x["id"] == str(b["item"]).upper()), None)
        if it is None:
            raise HTTPException(400, f"no moment {b['item']} in your footage")
        other = next((r for r in db.query("SELECT * FROM shots WHERE project_id=? AND id!=? AND make IN "
                                          "('footage','photo')", (pid, shot_id))
                      if _jl(r["opts"], {}).get("item") == it["id"]), None)
        if other is not None and o.get("item") and not b.get("_swapped"):
            # Already on screen in another shot: the two shots trade moments (2026-11-30: the
            # assistant put the same moment in two shots of a 9-shot cut).
            set_source(project, other["id"], {"item": o["item"], "_swapped": True})
            s = db.one("SELECT * FROM shots WHERE id=?", (shot_id,))
            before = editor.timings(pid)
        o.update(media=it["media"], item=it["id"], why=it.get("what") or "", score=it["score"])
        o.pop("frame", None)
        o.pop("speed", None)
        if it.get("talk"):
            o.update(talk=True, sound=True)
        else:
            o.pop("talk", None)
            o.pop("subs", None)
        if it["kind"] == "video":
            d = min(secs, it["to"] - it["from"])
            c = (it["best_from"] + it["best_to"]) / 2
            a = max(it["from"], min(c - d * 0.45, it["to"] - d))
            o["in"], o["out"], secs = round(a, 3), round(a + d, 3), round(d, 3)
            make = "footage"
        else:
            o.pop("in", None)
            o["move"] = o.get("move") or "in"
            make = "photo"
        db.run("UPDATE shots SET make=?, title=? WHERE id=?", (make, (it.get("what") or "")[:70], shot_id))
        m = db.one("SELECT thumb, analysis FROM prod_media WHERE id=?", (it["media"],))
        pic = _moment_thumb(m, it)
        if pic and s["asset_id"]:
            db.run("UPDATE assets SET path=? WHERE id=? AND orig_name LIKE 'footage-%'", (pic, s["asset_id"]))
    m = db.one("SELECT info, kind FROM prod_media WHERE id=?", (o.get("media"),))
    full = float(_jl(m["info"], {}).get("seconds") or 0) if m else 0
    if "in" in b or "out" in b:
        a = max(0.0, float(b.get("in", o.get("in", 0))))
        z = float(b.get("out", o.get("out", a + secs)))
        if full:
            z = min(z, full)
        if z - a < 0.3:
            raise HTTPException(400, "a shot needs at least 0.3 s of footage")
        sp = float(o.get("speed") or 1.0)     # a sped-up shot shows more footage than it lasts
        o["in"], o["out"], secs = round(a, 3), round(z, 3), round((z - a) / sp, 3)
    if "seconds" in b and s["make"] == "photo":
        secs = max(0.5, min(20.0, float(b["seconds"])))
    if isinstance(b.get("frame"), dict):
        f = b["frame"]
        o["frame"] = {"x": max(0, min(100, int(f.get("x", 50)))), "fit": bool(f.get("fit")),
                      "mine": True}
    if b.get("move") in MOVES:
        o["move"] = b["move"]
    if "sound" in b:
        o["sound"] = bool(b["sound"])
    if "caption" in b:
        # The words on screen are the person's to change; style stays unless they pick one.
        c = b["caption"] if isinstance(b["caption"], dict) else {"text": b["caption"]}
        text = str(c.get("text") or "").strip()[:200]
        if text:
            style = c.get("style") or (o.get("caption") or {}).get("style") or "caption"
            o["caption"] = {"text": text, "style": style if style in (
                "title", "caption", "step", "label", "place", "cta") else "caption"}
        else:
            o.pop("caption", None)
    if "subs_on" in b:
        o["subs_on"] = bool(b["subs_on"])
    if "speed" in b and s["make"] == "footage":
        sp = max(1.0, min(8.0, float(b["speed"] or 1)))
        if sp > 1.01:
            o["speed"], o["sound"] = round(sp, 2), False
        else:
            o.pop("speed", None)
        o["out"] = round(float(o.get("in") or 0) + secs * sp, 3)
    db.run("UPDATE shots SET opts=?, seconds=?, status='pending' WHERE id=?",
           (json.dumps(o), secs, shot_id))
    editor._follow_shots(pid, before)
    editor._touch(pid)


def set_look(project, theme: str, user=None, sfx: bool | None = None) -> dict:
    """Put a template (a built-in look, the person's own or a shared one) on a finished cut
    without re-cutting: same moments, same music; the shots are rendered again on the CPU
    (instantly for a template tried before)."""
    pid = project["id"]
    cut = _cut_state(pid)
    if not cut.get("settings"):
        raise HTTPException(400, "make the cut first")
    if cut.get("status") in ("queued", "music", "watching", "planning", "applying"):
        raise HTTPException(409, "a cut is being made; change the template when it is done")
    if user is None:
        from app import agent
        user = agent.load_user(project["user_id"])
    t = template_for(user, theme)
    if t is None:
        raise HTTPException(400, "unknown template; see the templates list")
    out = apply_template(pid, t, sfx)
    return {"theme": t.get("id"), "name": t.get("name"), "shots": out["shots"],
            "effects_kept": out["report"].get("kept"), "sound_effects": out["report"].get("sfx")}


def alternatives(pid: str, shot_id: str, n: int = 8) -> list[dict]:
    s = db.one("SELECT * FROM shots WHERE id=? AND project_id=?", (shot_id, pid))
    if s is None:
        raise HTTPException(404, "no such shot")
    used = {_jl(r["opts"], {}).get("item") for r in db.query("SELECT opts FROM shots WHERE project_id=?",
                                                              (pid,))}
    secs = float(s["seconds"] or 1)
    out = [x for x in catalogue(pid) if x["id"] not in used]
    out.sort(key=lambda x: -(x["score"] - (1.5 if x["kind"] == "video" and x["seconds"] < secs else 0)))
    return [{"id": x["id"], "what": x.get("what") or x["name"], "score": x["score"], "kind": x["kind"],
             "seconds": x["seconds"], "fits": x["kind"] == "photo" or x["seconds"] >= secs - 0.05,
             "thumb": f"/api/editor/{pid}/media/{x['media']}/moment/{x['id']}.jpg"} for x in out[:n]]


# =========================================================================== templates (2026-12-01)
# A template is the style layer over a finished cut (app/vtemplates.py): applying one rewrites
# each footage shot's effects and transitions and the sound-effect clips, then the shots are
# rendered again on the CPU. Each shot's render is cached per template, so going back to a
# template tried before is instant. Nothing here touches the GPU.

def template_for(user, key: str) -> dict | None:
    """A built-in, the person's own, or a shared template -- as clean data."""
    if key in vtemplates.BUILTIN:
        return vtemplates.BUILTIN[key]
    r = db.one("SELECT * FROM vtemplates WHERE id=? AND (user_id=? OR shared=1)",
               (key, user.id if user else ""))
    if r is None:
        return None
    t = _jl(r["data"], {})
    t["id"] = r["id"]
    return t


def _music_map(analysis: dict | None, film: float) -> dict:
    """The music's parts with their energy, and its downbeats, inside the film (film time)."""
    if not analysis:
        return {"sections": [], "downbeats": []}
    secs = [{"start": round(float(x["start"]), 3), "end": round(min(float(x["end"]), film), 3),
             "energy": round(float(x.get("energy", 0.5)), 3)}
            for x in analysis.get("sections") or [] if float(x["start"]) < film]
    downs = [round(float(b), 3) for b in analysis.get("downbeats") or [] if 0 < float(b) < film]
    return {"sections": secs, "downbeats": downs[:2000]}


async def ensure_music_map(pid: str) -> None:
    """Cuts made before templates existed: find the music's parts once (CPU, a second)."""
    cut = _cut_state(pid)
    if cut.get("sections") is not None or not cut.get("beats"):
        return
    c = db.one("SELECT path, trim_s, duration_s FROM prod_clips WHERE project_id=? AND track='music' AND "
               "status='ready' AND path IS NOT NULL ORDER BY start_s LIMIT 1", (pid,))
    if c is None or not Path(c["path"]).exists():
        _save_cut(pid, sections=[], downbeats=[])
        return
    try:
        a = await _analyse_music_file(c["path"])
        off = float(c["trim_s"] or 0)
        shifted = {"sections": [{**x, "start": x["start"] - off, "end": x["end"] - off}
                                for x in a.get("sections") or [] if x["end"] - off > 0],
                   "downbeats": [b - off for b in a.get("downbeats") or [] if b - off > 0]}
        _save_cut(pid, **_music_map(shifted, float(cut.get("film_s") or c["duration_s"] or 0)))
    except Exception as exc:                                   # noqa: BLE001
        log.warning("music map for %s: %s", pid, exc)
        _save_cut(pid, sections=[], downbeats=[])


def _cut_shots(pid: str) -> list:
    from app import editor
    return [r for r in editor.ordered_shots(pid) if r["make"] in FOOTAGE_MAKES]


def _shot_line(rows: list) -> list[dict]:
    out, t = [], 0.0
    for r in rows:
        o = _jl(r["opts"], {})
        out.append({"id": r["id"], "start": round(t, 3), "seconds": float(r["seconds"] or 0),
                    "talk": bool(o.get("talk")), "scene": r["scene_id"]})
        t += float(r["seconds"] or 0)
    return out


def _plan_for(pid: str, t: dict, rows: list) -> tuple[dict, list, dict]:
    cut = _cut_state(pid)
    line = _shot_line(rows)
    return vtemplates.expand(t, line, list(cut.get("beats") or []), list(cut.get("downbeats") or []),
                             [dict(x) for x in cut.get("sections") or []])


def _fx_opts(o: dict, p: dict, t: dict, k: int, n: int, it: dict | None) -> dict:
    """A shot's opts with the template's effects (and nothing left from the last template)."""
    o = dict(o)
    for key in ("fx", "tin", "tout", "fade_in", "fade_out", "stamp"):
        o.pop(key, None)
    if p.get("fx"):
        o["fx"] = p["fx"]
    if p.get("tin", "cut") != "cut":
        o["tin"] = p["tin"]
    if p.get("tout", "cut") != "cut":
        o["tout"] = p["tout"]
    fi, fo = (t.get("fade") or [0, 0.6])[:2]
    if k == 0 and fi:
        o["fade_in"] = fi
    if k == n - 1 and fo:
        o["fade_out"] = fo
    if (t.get("overlays") or {}).get("datestamp") and it and it.get("taken"):
        from datetime import datetime
        try:
            o["stamp"] = datetime.fromisoformat(it["taken"]).strftime("%b %d %Y").upper()
        except ValueError:
            pass
    return o


def apply_template(pid: str, t: dict, sfx: bool | None = None) -> dict:
    """Put a template on the cut: effects into each shot, sound effects onto the timeline."""
    from app import editor
    t, _ = vtemplates.clean(t, keep_id=True)
    rows = _cut_shots(pid)
    if not rows:
        raise HTTPException(400, "make the cut first")
    plan, effects, report = _plan_for(pid, t, rows)
    items = {x["id"]: x for x in catalogue(pid)}
    for k, r in enumerate(rows):
        o = _jl(r["opts"], {})
        new = _fx_opts(o, plan.get(r["id"]) or {}, t, k, len(rows), items.get(o.get("item")))
        if new != o:
            db.run("UPDATE shots SET opts=?, status='pending' WHERE id=?", (json.dumps(new), r["id"]))
    cut = _cut_state(pid)
    st = dict(cut.get("settings") or {})
    use_sfx = st.get("sfx", True) if sfx is None else bool(sfx)
    # Sound effects: our own small set (vtemplates.SFX), as clips on the ambience lane so the
    # person sees, moves or mutes them like any other sound.
    for c in db.query("SELECT id FROM prod_clips WHERE project_id=? AND name LIKE '✦ %'", (pid,)):
        db.run("DELETE FROM prod_clips WHERE id=?", (c["id"],))
    if use_sfx and t.get("sfx"):
        base = cfg.outputs_dir / "_sfx"
        for e in effects:
            path = vtemplates.sfx_path(base, e["name"])
            if path is None:
                continue
            secs = vtemplates.SFX[e["name"]][0]
            cid = editor._insert_clip(pid, "ambience", name=f"✦ {e['name']}", source_kind="upload",
                                      path=str(path), start_s=float(e["at"]), duration_s=secs, source_s=secs)
            db.run("UPDATE prod_clips SET gain_db=? WHERE id=?", ({"hit": -6, "whoosh": -9, "zap": -12}.get(e["name"], -9), cid))
    st.update(template=t, theme=t.get("id") or "custom", theme_choice=t.get("id") or "custom", sfx=use_sfx)
    _save_cut(pid, settings=st, template_report=report)
    editor._touch(pid)
    return {"template": t.get("id"), "name": t.get("name"), "shots": len(rows), "report": report}


def _render_key(o: dict, t: dict, W: int, H: int, fps: int) -> str:
    keep = {k: o.get(k) for k in ("media", "in", "out", "speed", "move", "frame", "caption", "subs", "subs_on",
                                  "fx", "tin", "tout", "fade_in", "fade_out", "stamp", "dim")}
    return hashlib.sha1(json.dumps([keep, vtemplates.digest(t), W, H, fps], sort_keys=True,
                                   default=str).encode()).hexdigest()[:12]


def _cut_template(pid: str) -> dict:
    st = _cut_state(pid).get("settings") or {}
    if isinstance(st.get("template"), dict):
        return st["template"]
    return vtemplates.BUILTIN.get(st.get("theme") or "", vtemplates.BUILTIN["natural"])


# ---- previews: the person's own cut in a template, small and fast, before choosing it

_previews: dict[str, dict] = {}


def _preview_dir(pid: str) -> Path:
    d = cfg.outputs_dir / pid / "tpreview"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _render_preview(pid: str, t: dict, key: str) -> None:
    import concurrent.futures as cf
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    W, H = export_size(db.params_of(project))
    w, h = (W // 3) // 2 * 2, (H // 3) // 2 * 2
    rows = _cut_shots(pid)
    plan, effects, report = _plan_for(pid, t, rows)
    items = {x["id"]: x for x in catalogue(pid)}
    st = _previews[key]
    st["total"] = len(rows)
    outs = [None] * len(rows)

    def one(k):
        r = rows[k]
        o = _fx_opts(_jl(r["opts"], {}), plan.get(r["id"]) or {}, t, k, len(rows), items.get(_jl(r["opts"], {}).get("item")))
        outs[k] = _conform(pid, r, w, h, opts=o, template=t, fps=15, preview=True)
        st["done"] = st.get("done", 0) + 1

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(one, range(len(rows))))
    d = _preview_dir(pid)
    lst = d / f"{key}.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in outs))
    film = sum(float(r["seconds"] or 0) for r in rows)
    out = d / f"{key}.mp4"
    music = db.one("SELECT path, trim_s FROM prod_clips WHERE project_id=? AND track='music' AND status='ready' "
                   "AND path IS NOT NULL ORDER BY start_s LIMIT 1", (pid,))
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst)]
    filters, n = [], 1
    if music and Path(music["path"]).exists():
        cmd += ["-ss", f"{float(music['trim_s'] or 0):.3f}", "-i", music["path"]]
        filters.append(f"[{n}:a]atrim=duration={film:.3f},afade=t=out:st={max(0, film - 1.2):.3f}:d=1.2[m]")
        n += 1
    labs = ["[m]"] if filters else []
    if t.get("sfx") and (_cut_state(pid).get("settings") or {}).get("sfx", True):
        for e in effects[:40]:
            p = vtemplates.sfx_path(cfg.outputs_dir / "_sfx", e["name"])
            if p is None:
                continue
            cmd += ["-i", str(p)]
            g = {"hit": 0.5, "whoosh": 0.35, "zap": 0.25}.get(e["name"], 0.35)
            filters.append(f"[{n}:a]volume={g},adelay={int(e['at'] * 1000)}:all=1[s{n}]")
            labs.append(f"[s{n}]")
            n += 1
    if labs:
        filters.append("".join(labs) + f"amix=inputs={len(labs)}:normalize=0:duration=longest,atrim=duration={film:.3f}[a]")
        cmd += ["-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-b:a", "96k"]
    cmd += ["-c:v", "copy", "-movflags", "+faststart", "-t", f"{film:.3f}", str(out)]
    r = _run(cmd, 600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace")[-300:])
    st.update(status="ready", url=f"/api/editor/{pid}/templates/preview/{key}.mp4", report=report)


def start_preview(project, user, key: str | None = None, data: dict | None = None) -> dict:
    pid = project["id"]
    if not _cut_shots(pid):
        raise HTTPException(400, "make the cut first")
    t = template_for(user, key) if key else None
    if t is None and isinstance(data, dict):
        t, _ = vtemplates.clean(data)
    if t is None:
        raise HTTPException(404, "no such template")
    rows = _cut_shots(pid)
    plan, effects, _ = _plan_for(pid, t, rows)      # what will actually happen, not just the recipe
    pkey = hashlib.sha1(json.dumps([pid, vtemplates.digest(t), plan, effects,
                                    [(r["id"], r["opts"], r["seconds"]) for r in rows],
                                    (_cut_state(pid).get("settings") or {}).get("sfx", True)],
                                   sort_keys=True, default=str).encode()).hexdigest()[:14]
    cur = _previews.get(pkey)
    if cur and cur["status"] in ("rendering", "ready") and (cur["status"] != "ready" or
                                                             (_preview_dir(pid) / f"{pkey}.mp4").exists()):
        return {"key": pkey, **{k: cur.get(k) for k in ("status", "url", "done", "total")}}
    _previews[pkey] = {"status": "rendering", "done": 0, "total": 0, "pid": pid}

    async def go():
        try:
            await ensure_music_map(pid)
            await asyncio.to_thread(_render_preview, pid, t, pkey)
        except Exception as exc:                               # noqa: BLE001
            log.warning("template preview %s failed: %s", pkey, exc)
            _previews[pkey].update(status="failed", error=str(exc)[:200])
    _spawn(go())
    return {"key": pkey, "status": "rendering", "done": 0, "total": 0}


# ---- the gallery

def gallery(pid: str | None, user) -> dict:
    cur = _cut_template(pid) if pid else None
    def card(t, where):
        return {"id": t.get("id"), "name": t.get("name"), "tagline": t.get("tagline"), "family": t.get("family"),
                "chips": vtemplates.effect_chips(t), "tags": t.get("tags") or [], "where": where,
                "accent": (t.get("text") or {}).get("accent", "FFFFFF"), "grade": t.get("grade"),
                "in_use": bool(cur and cur.get("id") and cur.get("id") == t.get("id"))}
    groups = [{"name": name, "items": [card(vtemplates.BUILTIN[k], "builtin") for k in
                                       [x["id"] for x in vtemplates.BUILTINS if x["id"] in ids]]}
              for name, ids in vtemplates.GROUPS]
    mine = [card({**_jl(r["data"], {}), "id": r["id"], "shared": r["shared"]}, "mine")
            for r in db.query("SELECT * FROM vtemplates WHERE user_id=? ORDER BY created_at DESC LIMIT 60",
                              (user.id,))]
    for m, r in zip(mine, db.query("SELECT shared, source FROM vtemplates WHERE user_id=? ORDER BY created_at DESC "
                                   "LIMIT 60", (user.id,))):
        m["shared"], m["source"] = bool(r["shared"]), r["source"]
    shared = [card({**_jl(r["data"], {}), "id": r["id"]}, "shared")
              for r in db.query("SELECT * FROM vtemplates WHERE shared=1 AND user_id!=? ORDER BY updated_at DESC "
                                "LIMIT 60", (user.id,))]
    st = (_cut_state(pid).get("settings") or {}) if pid else {}
    return {"groups": groups, "mine": mine, "shared": shared, "is_admin": bool(getattr(user, "is_admin", False)),
            "current": ({"id": cur.get("id"), "name": cur.get("name")} if cur else None),
            "sfx": st.get("sfx", True), "has_cut": bool(pid and _cut_shots(pid)),
            "jobs": [{k: v for k, v in j.items() if k != "pid"} for j in _designs.values()
                     if j.get("pid") == pid and j.get("status") == "designing"] if pid else []}


def save_template(user, t: dict, source: str, parent: str | None = None) -> dict:
    t, fixes = vtemplates.clean(t)
    tid = db.new_id("vt")
    now = db.now()
    t["id"] = tid
    t["builtin"] = False
    db.run("INSERT INTO vtemplates (id, user_id, name, data, shared, parent, source, created_at, updated_at) "
           "VALUES (?,?,?,?,0,?,?,?,?)", (tid, user.id, t["name"], json.dumps(t), parent, source, now, now))
    return {**t, "fixes": fixes}


# Quick tweaks: instant and free (no model), the common wishes as one tap.
TWEAKS = {
    "calmer": "Calmer", "punchier": "Punchier", "fewer": "Fewer effects", "colour": "More colour",
    "retro": "More retro", "clean": "Cleaner text",
}


def tweak(user, key: str, how: str) -> dict:
    t = template_for(user, key)
    if t is None:
        raise HTTPException(404, "no such template")
    t = json.loads(json.dumps(t))
    rules = t.get("rules") or []
    if how == "calmer":
        for r in rules:
            r["strength"] = round(max(0.1, r["strength"] * 0.6), 2)
            r["every"] = min(8, r["every"] * 2)
        rules[:] = [r for r in rules if r["do"] not in ("strobe", "shake", "zap") or r["on"] == "drop"]
        t["transitions"] = {k: ("cut" if v in ("glitch", "whip_left", "whip_right", "flash", "shake") and k != "drop" else v)
                            for k, v in (t.get("transitions") or {}).items()}
    elif how == "punchier":
        for r in rules:
            r["strength"] = round(min(1.0, r["strength"] * 1.35 + 0.1), 2)
        fam = t.get("family")
        if fam in vtemplates.ACCENTS["punch"][1] and not any(r["do"] == "punch" and r["on"] == "downbeat" for r in rules):
            rules.append({"on": "downbeat", "do": "punch", "energy": "mid", "every": 2, "strength": 0.6})
        tr = t.setdefault("transitions", {})
        if tr.get("drop", "cut") == "cut":
            tr["drop"] = "flash" if fam in ("punchy", "playful", "glitch") else "punch"
    elif how == "fewer":
        for r in rules:
            r["every"] = min(8, r["every"] * 2)
        t["rules"] = rules[:2]
        ov = t.setdefault("overlays", {})
        ov["glow"] = 0
        ov["grain"] = min(ov.get("grain", 0), 0.3)
    elif how == "colour":
        t["grade"] = {"natural": "vivid", "clean": "vivid", "faded": "warm_film", "bw": "teal_orange",
                      "soft_pastel": "bright_pop", "chill": "bright_pop", "cold": "neon"}.get(t.get("grade"), "bright_pop")
    elif how == "retro":
        ov = t.setdefault("overlays", {})
        ov.update(grain=max(0.5, ov.get("grain", 0)), vignette=max(0.4, ov.get("vignette", 0)), datestamp=True)
        t["grade"] = "warm_film" if t.get("grade") not in ("bw", "sepia") else t["grade"]
    elif how == "clean":
        t.setdefault("text", {}).update(font="Poppins SemiBold", title_font="Poppins ExtraBold", anim="fade")
    else:
        raise HTTPException(400, "unknown tweak")
    t["name"] = f"{t.get('name', 'Template')} · {TWEAKS[how].lower()}"[:40]
    t["version"] = int(t.get("version") or 1) + 1
    return save_template(user, t, "tweak", parent=key)


# ---- the designer: the person's thinking model writes new templates (a GPU turn of ~1 minute)

_designs: dict[str, dict] = {}


async def _design(job: str, pid: str | None, user, vibe: str, trend: str, base: dict | None, n: int) -> None:
    from app import agent, editor
    j = _designs[job]
    try:
        tags, kind, brief, line, sections = [], "montage", "", [], []
        if pid and _cut_shots(pid):
            await ensure_music_map(pid)
            st = _cut_state(pid).get("settings") or {}
            kind, brief = st.get("kind", "montage"), st.get("brief") or ""
            line = _shot_line(_cut_shots(pid))
            sections = _cut_state(pid).get("sections") or []
            for x in catalogue(pid):
                for g in (x.get("tags") or []) + (x.get("roles") or []):
                    if g not in tags:
                        tags.append(g)
        ask = [vtemplates.describe_cut(line, sections, kind, brief, tags) if line else "No cut yet: design general templates."]
        ask.append("Built-in templates already offered (do NOT repeat them): " + vtemplates.builtin_summary())
        if vibe:
            ask.append(f"The person wants: {vibe}")
        if trend:
            ask.append("What is trending right now, as the person describes it (borrow the STYLE -- pacing, "
                       f"effects, colour, text -- never a song): {trend}")
        if base:
            ask.append("Change THIS template as asked, keeping what works (answer one template): "
                       + json.dumps({k: base.get(k) for k in ("name", "family", "grade", "rules", "transitions",
                                                              "overlays", "text", "sfx", "music", "pace", "fade")}))
        ask.append(f"Write {n} template{'s' if n > 1 else ''}.")
        agent.use_planner_of(user.id)
        turn = agent.GpuTurn(None, say=lambda t: j.update(stage=t), urgent=False)
        try:
            await turn.acquire()
            j["stage"] = "Designing"
            out = await _see(turn, [{"role": "system", "content": vtemplates.DESIGN_RULES},
                                    {"role": "user", "content": "\n\n".join(ask)}],
                             vtemplates.DESIGN_SCHEMA, num_predict=3500)
        finally:
            await turn.release()
        made = []
        for t in (out.get("templates") or [])[:n]:
            saved = save_template(user, t, "trend" if trend else "tweak" if base else "designed",
                                  parent=(base or {}).get("id"))
            made.append({"id": saved["id"], "name": saved["name"], "fixes": saved.get("fixes")})
        if not made:
            raise RuntimeError("the model wrote no usable template")
        j.update(status="done", made=made)
        if pid:
            editor._touch(pid)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("template design failed: %s", exc)
        j.update(status="failed", error=str(exc)[:200])


def start_design(project, user, vibe: str = "", trend: str = "", base_key: str | None = None, n: int = 3) -> dict:
    vibe, trend = str(vibe or "").strip()[:600], str(trend or "").strip()[:2000]
    base = template_for(user, base_key) if base_key else None
    if not (vibe or trend or base):
        raise HTTPException(400, "describe the vibe (or paste what is trending)")
    job = db.new_id("tdj")
    pid = project["id"] if project else None
    _designs[job] = {"id": job, "status": "designing", "pid": pid, "vibe": vibe, "stage": "Waiting for the thinking model"}
    _spawn(_design(job, pid, user, vibe, trend, dict(base, id=base_key) if base else None, 1 if base else max(1, min(4, n))))
    return {"job": job, "status": "designing"}


# =========================================================================== reuse (2026-12-01)
# "you should enable users to reuse the audio/music/shots generated/stored from previous
# sessions ... this will also reduce the generation time" -- then "not always, give option":
# nothing is reused unless the person picks it. Footage from another production comes in
# already prepared, watched and listened to (its analysis is copied); a studio song or an
# uploaded song comes in as one of this production's songs; a clip the studio rendered in
# another production comes in as a new video and is watched like an upload.

def _link(src: str | None, dst: Path) -> str | None:
    """A hard link (same disk, no copy, survives the other production being deleted); a copy
    when linking is not possible."""
    if not src or not Path(src).exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.exists():
            dst.unlink()
        import os
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return str(dst)


def library(pid: str, user: auth.User) -> dict:
    """What this person made or uploaded before that this production could reuse."""
    here = {r["path"] for r in db.query("SELECT path FROM prod_media WHERE project_id=?", (pid,))}
    footage, songs, clips = [], [], []
    for p in db.query("SELECT id, title, updated_at FROM projects WHERE user_id=? AND id!=? "
                      "ORDER BY updated_at DESC LIMIT 60", (user.id, pid)):
        rows = db.query("SELECT * FROM prod_media WHERE project_id=? AND status='ready' ORDER BY idx",
                        (p["id"],))
        items = []
        for r in rows:
            info, an = _jl(r["info"], {}), _jl(r["analysis"], {})
            entry = {"id": r["id"], "kind": r["kind"], "name": r["name"], "seconds": info.get("seconds"),
                     "thumb": f"/api/editor/{p['id']}/media/{r['id']}/thumb.jpg" if r["thumb"] else None,
                     "what": (an.get("what") or (next((m.get("what") for m in an.get("moments") or []
                                                       if m.get("what")), "")) or "")[:90],
                     "place": geo.label(info.get("place")) or None, "taken": info.get("taken")}
            if r["kind"] == "music":
                songs.append({**entry, "from": p["title"], "bpm": an.get("bpm"), "source": "uploaded"})
            else:
                items.append(entry)
        if items:
            footage.append({"project_id": p["id"], "title": p["title"], "items": items})
        for sh in db.query("SELECT id, title, seconds, clip_path, make FROM shots WHERE project_id=? AND "
                           "status='done' AND clip_path IS NOT NULL AND make NOT IN ('footage','photo') "
                           "ORDER BY idx", (p["id"],)):
            if sh["clip_path"] and Path(sh["clip_path"]).exists():
                clips.append({"id": sh["id"], "title": sh["title"] or "Shot", "seconds": sh["seconds"],
                              "from": p["title"], "project_id": p["id"],
                              "preview": f"/api/editor/{p['id']}/shots/{sh['id']}/clip"})
    for m in db.query("SELECT id, title, duration_s, path, created_at, params FROM music WHERE user_id=? AND "
                      "status='succeeded' ORDER BY created_at DESC LIMIT 60", (user.id,)):
        if m["path"] and Path(m["path"]).exists() and m["path"] not in here:
            songs.append({"id": m["id"], "kind": "music", "name": m["title"] or "Studio song",
                          "seconds": m["duration_s"], "from": "made in the studio", "source": "studio",
                          "taken": None})
    return {"footage": footage, "songs": songs[:80], "clips": clips[:120]}


def import_items(project, user: auth.User, ids: list) -> dict:
    """Bring the chosen earlier items into this production. Returns the new media ids."""
    pid = project["id"]
    ids = [str(x) for x in (ids or [])][:MAX_ITEMS]
    n = db.one("SELECT COUNT(*) AS n FROM prod_media WHERE project_id=?", (pid,))["n"]
    if n + len(ids) > MAX_ITEMS:
        raise HTTPException(400, f"a production holds up to {MAX_ITEMS} files; remove some first")
    added, ready, again = [], 0, 0
    now = db.now()
    for x in ids:
        idx = (db.one("SELECT MAX(idx) AS m FROM prod_media WHERE project_id=?", (pid,))["m"] or 0) + 1
        mid = db.new_id("med")
        d = _dir(pid)
        if x.startswith("med_"):
            r = db.one("SELECT m.* FROM prod_media m JOIN projects p ON p.id=m.project_id WHERE m.id=? AND "
                       "p.user_id=? AND m.status='ready'", (x, user.id))
            if r is None:
                continue
            ext = Path(r["path"]).suffix or ".mp4"
            path = _link(r["path"], d / f"{mid}{ext}")
            if path is None:
                continue
            proxy = _link(r["proxy"], d / f"{mid}_p{Path(r['proxy']).suffix}") if r["proxy"] else None
            thumb = _link(r["thumb"], d / f"{mid}_t.jpg") if r["thumb"] else None
            an = _jl(r["analysis"], {})
            for m in an.get("moments") or []:
                if m.get("thumb"):
                    m["thumb"] = _link(m["thumb"], d / f"{mid}_m{m['k']}.jpg")
                m.pop("use", None)
            db.run("INSERT INTO prod_media (id, project_id, user_id, idx, kind, name, mime, size, received, "
                   "path, proxy, thumb, status, message, info, analysis, use, created_at, updated_at) "
                   "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (mid, pid, user.id, idx, r["kind"], r["name"], r["mime"], r["size"], r["size"], path,
                    proxy, thumb, "ready", "From your library · " + (r["message"] or "ready"), r["info"],
                    json.dumps(an), "auto", now, now))
            ready += 1
        elif x.startswith("mus_"):
            m = db.one("SELECT * FROM music WHERE id=? AND user_id=? AND status='succeeded'", (x, user.id))
            if m is None or not m["path"]:
                continue
            ext = Path(m["path"]).suffix or ".mp3"
            path = _link(m["path"], d / f"{mid}{ext}")
            if path is None:
                continue
            name = ((m["title"] or "Studio song")[:150] + ext)
            db.run("INSERT INTO prod_media (id, project_id, user_id, idx, kind, name, mime, size, received, "
                   "path, status, message, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (mid, pid, user.id, idx, "music", name, "audio/mpeg", Path(path).stat().st_size,
                    Path(path).stat().st_size, path, "preparing", "From your library", now, now))
            again += 1          # the beats are found again (about a second)
        elif x.startswith("sht_"):
            sh = db.one("SELECT s.* FROM shots s JOIN projects p ON p.id=s.project_id WHERE s.id=? AND "
                        "p.user_id=?", (x, user.id))
            if sh is None or not sh["clip_path"]:
                continue
            path = _link(sh["clip_path"], d / f"{mid}.mp4")
            if path is None:
                continue
            db.run("INSERT INTO prod_media (id, project_id, user_id, idx, kind, name, mime, size, received, "
                   "path, status, message, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (mid, pid, user.id, idx, "video", ((sh["title"] or "Studio clip")[:150] + ".mp4"),
                    "video/mp4", Path(path).stat().st_size, Path(path).stat().st_size, path, "preparing",
                    "From your library", now, now))
            again += 1
        else:
            continue
        added.append(mid)
    from app import editor
    editor._touch(pid)
    return {"added": added, "ready": ready, "to_prepare": again}


# =========================================================================== worker

async def worker() -> None:
    """Prepare and analyse uploads, watch them on the GPU, run cuts, conform footage shots."""
    db.run("UPDATE prod_media SET status='preparing' WHERE status='analysing'")
    watching: set[str] = set()
    while True:
        try:
            for r in db.query("SELECT id FROM prod_media WHERE status='preparing' ORDER BY created_at"):
                if r["id"] not in _busy:
                    _busy.add(r["id"])
                    _spawn(_prepare_one(r["id"]))
            for r in db.query("SELECT id, project_id, analysis FROM prod_media WHERE kind='video' AND "
                              "status IN ('watching','ready') AND proxy IS NOT NULL"):
                if "listen:" + r["id"] not in _busy and not _jl(r["analysis"], {}).get("speech_done") \
                        and _wants_speech(r["project_id"]):
                    _busy.add("listen:" + r["id"])
                    _spawn(_listen(r["id"]))
            for r in db.query("SELECT DISTINCT project_id FROM prod_media WHERE status='watching'"):
                pid = r["project_id"]
                if pid not in watching and not watching:      # one project on the GPU at a time
                    watching.add(pid)

                    async def go(p=pid):
                        try:
                            await _watch_project(p)
                        except Exception:                      # noqa: BLE001
                            log.exception("watching footage of %s failed", p)
                            await asyncio.sleep(30)
                        finally:
                            watching.discard(p)
                    _spawn(go())
            for r in db.query("SELECT id, params_json FROM projects WHERE params_json LIKE '%\"_cut\"%'"):
                c = (json.loads(r["params_json"] or "{}").get("_cut") or {})
                if c.get("status") in ("queued", "music", "watching", "planning", "applying") and \
                        "cut:" + r["id"] not in _busy:
                    _busy.add("cut:" + r["id"])
                    _spawn(_run_cut(r["id"]))
            for s in db.query("SELECT id FROM shots WHERE make IN ('footage','photo') AND "
                              "status IN ('pending','stale')"):
                if s["id"] not in _busy:
                    _busy.add(s["id"])
                    _spawn(_conform_one(s["id"]))
        except Exception:                                      # noqa: BLE001
            log.exception("footage worker survived an error")
        await asyncio.sleep(1.5)


# =========================================================================== views

def view(pid: str) -> dict:
    """The Footage panel's state: files, what was found, recommendations, the cut."""
    items = []
    for r in db.query("SELECT * FROM prod_media WHERE project_id=? ORDER BY idx", (pid,)):
        info, an = _jl(r["info"], {}), _jl(r["analysis"], {})
        v = {"id": r["id"], "n": r["idx"], "kind": r["kind"], "name": r["name"], "status": r["status"],
             "message": r["message"], "error": r["error"], "size": r["size"], "received": r["received"],
             "use": r["use"], "seconds": info.get("seconds"), "width": info.get("width"),
             "height": info.get("height"),
             "thumb": f"/api/editor/{pid}/media/{r['id']}/thumb.jpg" if r["thumb"] else None,
             "preview": f"/api/editor/{pid}/media/{r['id']}/preview" if r["proxy"] or r["kind"] == "music"
             else None, "taken": info.get("taken"), "place": geo.label(info.get("place")) or None,
             "speech": len(an.get("speech") or []) if r["kind"] == "video" else None}
        if r["kind"] == "video":
            v["moments"] = [{"id": f"V{r['idx']}.{m['k']}", "k": m["k"], "from": m["from"], "to": m["to"],
                             "what": m.get("what"), "who": m.get("who"), "shot": m.get("shot"),
                             "quality": m.get("quality", m.get("cpu_quality")),
                             "interest": m.get("interest"), "problems": m.get("problems") or [],
                             "use": m.get("use", "auto"), "best_from": m.get("best_from"),
                             "best_to": m.get("best_to"),
                             "thumb": f"/api/editor/{pid}/media/{r['id']}/moment/V{r['idx']}.{m['k']}.jpg"
                             if m.get("thumb") else None} for m in an.get("moments") or []]
        elif r["kind"] == "photo":
            v.update({k: an.get(k) for k in ("what", "who", "quality", "interest", "problems", "same_as")})
        else:
            v.update(bpm=an.get("bpm"), parts=len(an.get("sections") or []),
                     sections=an.get("sections") or [])
        items.append(v)
    cut = _cut_state(pid)
    return {"items": items, "recommend": recommend(pid) if items else None, **cutkinds.for_ui(),
            "tpl_all": [{"key": t["id"], "name": t["name"], "sub": t["tagline"]} for t in vtemplates.BUILTINS],
            "cut": {k: cut.get(k) for k in ("status", "stage", "settings", "summary", "note", "error",
                                            "film_s", "started", "at", "parts", "title", "fixes")},
            "last_song": bool(cut.get("music_clip") and db.one(
                "SELECT 1 FROM prod_clips WHERE id=? AND status='ready'", (cut.get("music_clip"),))),
            "beats": cut.get("beats") or [], "limits": {"file_gb": 2, "items": MAX_ITEMS,
                                                         "chunk": CHUNK_BYTES}}


def describe_for_agent(pid: str) -> str:
    """The footage, in a few lines, for the assistant's planner."""
    rows = db.query("SELECT kind, status FROM prod_media WHERE project_id=?", (pid,))
    if not rows:
        return ""
    items = catalogue(pid)
    rec = recommend(pid)
    cut = _cut_state(pid)
    count = {k: sum(1 for r in rows if r["kind"] == k) for k in ("video", "photo", "music")}
    busy = sum(1 for r in rows if r["status"] in ("uploading", "preparing", "analysing", "watching"))
    top = sorted(items, key=lambda x: -x["score"])[:25]
    lines = [f"THE PERSON'S OWN FOOTAGE: {count['video']} videos, {count['photo']} photos, "
             f"{count['music']} songs; {busy} still being uploaded or watched. "
             f"Suggested: {rec['length']} s ({rec['length_why']}), {rec['aspect']} ({rec['aspect_why']}), "
             f"pace {rec['pace']}. Suggested kind: {rec['kind']} ({rec['kind_why']}); look "
             f"{rec['theme']}."]
    meta = []
    if rec.get("places"):
        meta.append("filmed in " + ", ".join(rec["places"][:6]))
    if rec.get("days"):
        meta.append(f"over {rec['days']} day{'s' if rec['days'] != 1 else ''}")
    if rec.get("talk"):
        meta.append(f"{rec['talk']} pieces of someone talking ({rec['talk_s']} s; T ids)")
    if rec.get("trip_title"):
        meta.append(f"a trip title could be \"{rec['trip_title']}\"")
    if meta:
        lines.append("When/where/talk: " + "; ".join(meta) + ".")
    lines.append(cutkinds.planner_brief())
    if cut.get("status"):
        lines.append(f"Cut: {cut.get('status')} -- {cut.get('stage')}"
                     + (f"; {cut.get('summary')}" if cut.get("summary") else "")
                     + (f"; settings {json.dumps(cut.get('settings'))}" if cut.get("settings") else ""))
    lines += [f"  {x['id']} {'photo' if x['kind'] == 'photo' else str(x['seconds']) + 's'} "
              f"score {x['score']}: {x.get('what') or x['name']}"
              + (f" [{', '.join(x['roles'][:3])}]" if x.get("roles") else "")
              + (f" SAYS \"{cutkinds._short(x.get('says') or '', 80)}\"" if x.get("talk") else "")
              for x in top]
    return "\n".join(lines)


# =========================================================================== routes

def _prod(request: Request, pid: str):
    from app import editor
    user = editor._user(request)
    return user, editor.production(user, pid)


@router.post("/api/editor/{pid}/media")
async def api_start(pid: str, request: Request):
    user, project = _prod(request, pid)
    b = await request.json()
    return start_upload(pid, user, b.get("name"), b.get("size"), b.get("mime") or "")


@router.put("/api/editor/{pid}/media/{mid}/chunk")
async def api_chunk(pid: str, mid: str, offset: int, request: Request):
    _prod(request, pid)
    return await put_chunk(pid, mid, offset, request)


@router.post("/api/editor/{pid}/media/{mid}/done")
async def api_done(pid: str, mid: str, request: Request):
    _prod(request, pid)
    return finish_upload(pid, mid)


@router.post("/api/editor/{pid}/media/{mid}/delete")
async def api_delete(pid: str, mid: str, request: Request):
    _prod(request, pid)
    delete_media(pid, mid)
    return {"ok": True}


@router.post("/api/editor/{pid}/media/{mid}/use")
async def api_use(pid: str, mid: str, request: Request):
    _prod(request, pid)
    b = await request.json()
    use = b.get("use") if b.get("use") in ("auto", "must", "never") else "auto"
    row = _media(pid, mid)
    if b.get("moment") is not None:
        an = _jl(row["analysis"], {})
        for m in an.get("moments") or []:
            if m["k"] == int(b["moment"]):
                m["use"] = use
        _set(mid, analysis=json.dumps(an))
    else:
        _set(mid, use=use)
    return {"ok": True}


def _remake_thumb(row, path: str, at: float | None) -> bool:
    """A thumbnail that went missing is made again from the preview copy."""
    if not row["proxy"] or not Path(row["proxy"]).exists():
        return False
    if row["kind"] == "photo":
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", row["proxy"], "-vf", "scale=360:-2", "-q:v", "4", path]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{at or 0:.2f}", "-i", row["proxy"], "-frames:v", "1",
               "-vf", "scale=320:-2", "-q:v", "4", path]
    return _run(cmd, 60).returncode == 0 and Path(path).exists()


@router.get("/api/editor/{pid}/media/{mid}/thumb.jpg")
async def api_thumb(pid: str, mid: str, request: Request):
    _prod(request, pid)
    row = _media(pid, mid)
    if row["thumb"] and not Path(row["thumb"]).exists():
        await asyncio.to_thread(_remake_thumb, row, row["thumb"], 1.0)
    if not row["thumb"] or not Path(row["thumb"]).exists():
        raise HTTPException(404)
    return FileResponse(row["thumb"], media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/api/editor/{pid}/media/{mid}/moment/{item}.jpg")
async def api_moment(pid: str, mid: str, item: str, request: Request):
    _prod(request, pid)
    row = _media(pid, mid)
    if row["kind"] == "photo":
        p = row["thumb"]
    else:
        k = int(item.split(".")[-1]) if "." in item else -1
        mo = next((m for m in _jl(row["analysis"], {}).get("moments") or [] if m["k"] == k), {})
        p = mo.get("thumb")
        if p and not Path(p).exists():
            await asyncio.to_thread(_remake_thumb, row, p, (mo["from"] + mo["to"]) / 2)
    if p and not Path(p).exists() and row["kind"] == "photo":
        await asyncio.to_thread(_remake_thumb, row, p, None)
    if not p or not Path(p).exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/api/editor/{pid}/media/{mid}/preview")
async def api_preview(pid: str, mid: str, request: Request):
    _prod(request, pid)
    row = _media(pid, mid)
    p = row["path"] if row["kind"] == "music" else row["proxy"]
    if not p or not Path(p).exists():
        raise HTTPException(404)
    mt = {"video": "video/mp4", "photo": "image/jpeg"}.get(row["kind"]) or row["mime"] or "audio/mpeg"
    return FileResponse(p, media_type=mt)


@router.post("/api/editor/{pid}/cut")
async def api_cut(pid: str, request: Request):
    user, project = _prod(request, pid)
    return start_cut(project, user, await request.json())


@router.get("/api/editor/{pid}/footage-library")   # was /library, shadowed by the cast list (editor.py)
async def api_library(pid: str, request: Request):
    user, project = _prod(request, pid)
    return library(pid, user)


@router.post("/api/editor/{pid}/library/import")
async def api_library_import(pid: str, request: Request):
    user, project = _prod(request, pid)
    b = await request.json()
    return import_items(project, user, b.get("ids") or [])


@router.post("/api/editor/{pid}/cut/look")
async def api_cut_look(pid: str, request: Request):
    user, project = _prod(request, pid)
    b = await request.json()
    await ensure_music_map(pid)
    return set_look(project, str(b.get("theme") or b.get("template") or ""), user,
                    b.get("sfx") if "sfx" in b else None)


@router.get("/api/editor/{pid}/templates")
async def api_templates(pid: str, request: Request):
    user, project = _prod(request, pid)
    return gallery(pid, user)


@router.post("/api/editor/{pid}/templates/preview")
async def api_template_preview(pid: str, request: Request):
    user, project = _prod(request, pid)
    b = await request.json()
    return start_preview(project, user, b.get("id"), b.get("data"))


@router.get("/api/editor/{pid}/templates/preview/{key}")
async def api_template_preview_state(pid: str, key: str, request: Request):
    _prod(request, pid)
    key = key.removesuffix(".mp4")
    st = _previews.get(key)
    if request.url.path.endswith(".mp4"):
        p = _preview_dir(pid) / f"{key}.mp4"
        if not p.exists():
            raise HTTPException(404)
        return FileResponse(p, media_type="video/mp4")
    if st is None or st.get("pid") != pid:
        raise HTTPException(404, "no such preview")
    return {k: st.get(k) for k in ("status", "url", "done", "total", "error")}


@router.post("/api/editor/{pid}/templates/design")
async def api_template_design(pid: str, request: Request):
    user, project = _prod(request, pid)
    b = await request.json()
    return start_design(project, user, b.get("vibe") or "", b.get("trend") or "", b.get("base"), int(b.get("n") or 3))


@router.get("/api/editor/{pid}/templates/design/{job}")
async def api_template_design_state(pid: str, job: str, request: Request):
    _prod(request, pid)
    j = _designs.get(job)
    if j is None or j.get("pid") != pid:
        raise HTTPException(404, "no such design job")
    return {k: j.get(k) for k in ("status", "stage", "made", "error")}


@router.post("/api/editor/{pid}/templates/tweak")
async def api_template_tweak(pid: str, request: Request):
    user, project = _prod(request, pid)
    b = await request.json()
    t = tweak(user, str(b.get("id") or ""), str(b.get("how") or ""))
    return {"id": t["id"], "name": t["name"]}


@router.post("/api/templates/{tid}/delete")
async def api_template_delete(tid: str, request: Request):
    from app import editor
    user = editor._user(request)
    db.run("DELETE FROM vtemplates WHERE id=? AND user_id=?", (tid, user.id))
    return {"ok": True}


@router.post("/api/templates/{tid}/share")
async def api_template_share(tid: str, request: Request):
    """An admin puts a template in everyone's gallery (or takes it out)."""
    from app import editor
    user = editor._user(request)
    if not user.is_admin:
        raise HTTPException(403, "only an admin can share templates with everyone")
    b = await request.json()
    db.run("UPDATE vtemplates SET shared=?, updated_at=? WHERE id=?", (1 if b.get("shared", True) else 0, db.now(), tid))
    return {"ok": True}


@router.post("/api/editor/{pid}/cut/stop")
async def api_cut_stop(pid: str, request: Request):
    _prod(request, pid)
    stop_cut(pid)
    return {"ok": True}


@router.post("/api/editor/{pid}/shots/{sid}/source")
async def api_source(pid: str, sid: str, request: Request):
    user, project = _prod(request, pid)
    set_source(project, sid, await request.json())
    return {"ok": True}


@router.get("/api/editor/{pid}/shots/{sid}/alternatives")
async def api_alternatives(pid: str, sid: str, request: Request):
    _prod(request, pid)
    return {"items": alternatives(pid, sid)}
