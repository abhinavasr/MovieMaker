"""A band for a person's own singing (see worker.py). Studio network only, no port.

  POST /band         voice (48 kHz stereo WAV) + spec {job, prompt, bpm, key, seeds}
                     -> {takes: [{file, seed}], ...}; 503 = the card is full, try again later
  GET  /out/<job>/<n>.flac    a take: the band alone, as long as the voice sent
  DELETE /out/<job>           forget it, and stop it if it is still playing
  GET  /healthz

Callers (app/band.py for the studio, batiyao-mcp for the engine) hold a WIS GPU turn first.
Nothing stays on the card, or in memory, between jobs: each runs in its own process.
"""
import asyncio
import json
import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

OUT = Path(os.getenv("BAND_OUT", "/tmp/band"))
ID = re.compile(r"^[a-z]{3,5}_[A-Za-z0-9]{6,40}$")
KEY = re.compile(r"^[A-G][#b]? (major|minor)$")
TIMEOUT_S = 20 * 60
KEEP_S = 2 * 3600
MAX_TAKES = 4
MAX_UPLOAD = 200 * 1024 * 1024
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("band")
app = FastAPI(title="studio-band")
card = asyncio.Lock()
running: dict = {}


def _dir(job: str) -> Path:
    if not ID.match(job or ""):
        raise HTTPException(400, "bad job")
    return OUT / job


def _spec(raw: str) -> dict:
    try:
        s = json.loads(raw)
        out = {"job": str(s["job"]), "prompt": str(s["prompt"]).strip()[:2000],
               "bpm": int(s["bpm"]), "key": str(s["key"]), "seeds": [int(x) for x in s["seeds"]]}
    except (ValueError, KeyError, TypeError):
        raise HTTPException(400, "spec needs job, prompt, bpm, key and seeds")
    if not out["prompt"] or not 30 <= out["bpm"] <= 300 or not KEY.match(out["key"]) \
            or not 1 <= len(out["seeds"]) <= MAX_TAKES:
        raise HTTPException(400, "spec is out of range")
    return out


def _stop(job: str) -> None:
    old = running.pop(job, None)
    if old and old["proc"] and old["proc"].returncode is None:
        old["proc"].kill()


@app.get("/healthz")
async def healthz():
    return {"ok": True, "busy": next(iter(running), None)}


@app.post("/band")
async def band(spec: str = Form(...), voice: UploadFile = File(...)):
    s = _spec(spec)
    where = _dir(s["job"])
    for old in OUT.glob("*"):                                   # whatever a caller never collected
        if old.name not in running and time.time() - old.stat().st_mtime > KEEP_S:
            shutil.rmtree(old, ignore_errors=True)
    raw = await voice.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "the voice is too long")
    _stop(s["job"])            # asked again: the caller restarted and will not collect the first
    mine = running[s["job"]] = {"proc": None}
    done = False
    try:
        async with card:
            if running.get(s["job"]) is not mine:
                raise HTTPException(410, "cancelled")
            shutil.rmtree(where, ignore_errors=True)
            where.mkdir(parents=True)
            (where / "voice.wav").write_bytes(raw)
            result = where / "result.json"
            (where / "spec.json").write_text(json.dumps(
                {**s, "voice": str(where / "voice.wav"), "out": str(where), "result": str(result)}))
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(Path(__file__).with_name("worker.py")), str(where / "spec.json"))
            mine["proc"] = proc
            try:
                await asyncio.wait_for(proc.wait(), TIMEOUT_S)
            except asyncio.TimeoutError:
                raise HTTPException(500, f"the band took longer than {TIMEOUT_S // 60} minutes")
            finally:
                if proc.returncode is None:                     # timed out, or the caller went away
                    proc.kill()
                    await proc.wait()
            if running.get(s["job"]) is not mine:
                raise HTTPException(410, "cancelled")
            if not result.exists():
                raise HTTPException(500, f"the band player stopped (exit {proc.returncode})")
            res = json.loads(result.read_text())
            if not res["ok"]:
                if res.get("oom"):
                    raise HTTPException(503, "the GPU is out of memory")
                raise HTTPException(500, res["error"])
            log.info("%s: %s", s["job"], res["result"])
            done = True
            return res["result"]
    finally:
        if running.get(s["job"]) is mine:
            running.pop(s["job"])
            for name in ("voice.wav", "spec.json", "result.json"):
                (where / name).unlink(missing_ok=True)
            if not done:
                shutil.rmtree(where, ignore_errors=True)


@app.get("/out/{job}/{name}")
async def out(job: str, name: str):
    path = _dir(job) / name
    if not re.fullmatch(r"\d\.flac", name) or not path.exists():
        raise HTTPException(404, "no such take")
    return FileResponse(path, media_type="audio/flac")


@app.delete("/out/{job}")
async def forget(job: str):
    where = _dir(job)
    _stop(job)
    shutil.rmtree(where, ignore_errors=True)
    return {"ok": True}
