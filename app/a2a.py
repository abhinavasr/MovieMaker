"""Story Studio as an x402 supplier on Batiyao: the studio ASSISTANT behind A2A, paid in BuckBuck.

2026-12-14, the owner: "pull the specs from batiyao developer and make sure we implement x402"; then
"for all the A2A requests, make sure we use Qwen4 to analyse, plan and then execute with the best
model which is fit for purpose. ensure we continue to keep updating the client Agent" and
"basically the agentic flow that we have on our studio gets enabled via this".
Spec: https://developer.batiyao.com/suppliers.md (A2A 0.3 JSON-RPC + a2a-x402 v0.1; Batiyao =
Verifier). Its section 2.2 "What Batiyao sends and follows today" (2026-12-14): a price may come on a
later tasks/get; every request is a NEW context (no follow-ups); no questions back (input-required
without a payment ends the task); text in only; files out as A2A file parts, fetched when the task
stops working.

The flow (owner's choices 2026-12-14: corrections included, a partly failed request is delivered
and charged nothing, media jobs first):
  1. message/send -> a family-safe check (qwen4, separate on purpose) -> a NEW assistant
     conversation (app/agent.py) owned by a guest account until someone pays, with A2A rules for
     the planner: plan the whole job at once, the best-fit model and why, media tools only, never
     ask (pick defaults and say which).
  2. The planner (Qwen4) plans. agent._turn calls gate() before running GPU steps: the turn stops,
     and the task asks input-required + x402.payment.required with the AT-COST price of exactly
     those steps (step_gpu_seconds) and the planner's own words.
  3. Payment -> /x402/verify -> the conversation moves to the payer's own account -> agent runs
     the approved steps unchanged (take_approved), then reviews and fixes as it always does (fixes
     are free).
  4. While it works, every tasks/get reads the assistant's live activity and each job's queue,
     progress and time left. When it is idle with nothing running: everything asked for was
     made -> /x402/settle -> completed with file parts; otherwise completed, delivered as is,
     NOT settled. An authorization lives at most 10 minutes: if it expired before the work
     finished, the finished task asks for payment again (Batiyao pays a later ask from the
     allowance) and the files go out once that settles.

Prices: electricity of the GPU time at Irish rates, 1 BB = 1 USD (owner, 2026-12-14); Batiyao's fee
is 0.05 % rounded DOWN (none under 2 BB).
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import re
import secrets
import time

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app import auth, db, service
from app.config import cfg

log = logging.getLogger("studio.a2a")
router = APIRouter()

X402_URI = "https://github.com/google-a2a/a2a-x402/v0.1"
NETWORK, ASSET, SCHEME = "batiyao:buckbuck", "BB", "exact"
MAX_TIMEOUT = 600            # Batiyao cuts longer to 600
REPLY_BUDGET = 45.0          # Batiyao wants an answer within 60 s
MAX_SETTLE_TRIES = 8
MAX_WORDS = 20000
GUEST = "batiyao-guest"      # owns a conversation until someone pays for it

# --- the cost model (measured on this box, an RTX 4090 at its 450 W limit) -------------------
# Electricity: Electric Ireland's standard 24-hour unit rate from 1 July 2026, 38.04c/kWh incl.
# VAT. Whole box while generating ~0.6 kW (GPU 450 W + CPU/board/PSU losses). 1 BB = 1 USD.
EUR_PER_KWH = float(os.environ.get("STUDIO_X402_EUR_PER_KWH") or 0.3804)
USD_PER_EUR = float(os.environ.get("STUDIO_X402_USD_PER_EUR") or 1.16)
BOX_KW = float(os.environ.get("STUDIO_X402_KW") or 0.6)
FEE_BP = 5                   # Batiyao: 0.05 %, rounded DOWN to whole millis (none under 2 BB)
PLAN_S = 60                  # Qwen4 planning + one review of the result, on the card
JUDGE_S = 5                  # the family-safe read of the request
# GPU seconds per job. Pictures: WIS jobs 2026-12-13 (H3 47-66 s for the studio; Nemotron 42 s;
# Qwen turbo 24 s, Qwen 56 s, Qwen edit 218 s); 25 s measured for a 1024 square on 2026-12-14.
IMAGE_S = {"minimax-h3-image": 58, "nemotron-image": 42, "qwen-image-2.1-turbo": 24,
           "qwen-image-2.1": 56, "qwen-image-edit-2511": 218}
SPEECH_LOAD_S, CHARS_PER_S = 10, 15            # TTS ~1 s per spoken second; ~15 characters a s
SONG_S = 120                                   # default song length (lyricist._lines_for)
SONG_RATE = {"ace-step": 0.7, "flash": 0.3}    # ACE 42 s per 60 s song, Flash 18 s
BAND_RATE = 0.3                                # DiffSynth: 15 s a take for a 50 s song
LYRICS_S, SOURCE_S, SEPARATE_S = 30, 180, 30   # qwen4 lyrics; an unknown source track; UVR
VIDEO_S_PER_S, FIRST_FRAME_S, RESTYLE_S = 26, 60, 360   # H3 i2v ~2m15 per 5.2 s; restyle 10 s
VOICE_JOB_S, OTHER_HEAVY_S = 150, 120

# The jobs offered through A2A for now (owner: "media jobs first, then grow"). Their tools are read
# from the job skills themselves, so a renamed tool or a new media skill follows by itself.
A2A_SKILLS = ("make-a-picture", "change-my-photo", "animate-a-picture", "make-a-video-from-words",
              "restyle-my-video", "read-it-aloud", "make-a-song", "change-my-song",
              "take-the-singer-out", "pull-one-part-out", "check-on-my-video", "show-my-pictures",
              "show-my-songs", "show-my-projects")
ALWAYS_TOOLS = {"get_image", "get_speech", "get_music", "get_status", "list_images",
                "list_speech", "list_music", "list_projects", "list_voices", "get_guide",
                "studio_status", "retry_job"}

REASONS = {
    "invalid_signature": "INVALID_SIGNATURE", "wrong_recipient": "INVALID_SIGNATURE",
    "unknown_payment": "INVALID_SIGNATURE", "expired_payment": "EXPIRED_PAYMENT",
    "payment_not_yet_valid": "EXPIRED_PAYMENT", "amount_mismatch": "INVALID_AMOUNT",
    "invalid_network": "NETWORK_MISMATCH", "unsupported_scheme": "NETWORK_MISMATCH",
    "duplicate_payment": "DUPLICATE_NONCE", "insufficient_funds": "INSUFFICIENT_FUNDS",
    "supplier_not_active": "SETTLEMENT_FAILED",
}
# What a person may send (Batiyao: pictures, sound, video or PDF as 24 h links, 2026-12-14).
IN_MODES = ["text/plain", "image/png", "image/jpeg", "image/webp", "audio/mpeg", "audio/wav",
            "audio/mp4", "video/mp4", "video/quicktime", "application/pdf"]
MIMES = {"image": "image/png", "speech": "audio/mpeg", "music": "audio/mpeg",
         "project": "video/mp4"}
WHAT = {"image": "picture", "speech": "audio", "music": "song", "project": "video"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS a2a_payers (
    payer      TEXT PRIMARY KEY,           -- bp_... (Batiyao's per-supplier payer id)
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS a2a_tasks (
    id          TEXT PRIMARY KEY,
    context_id  TEXT NOT NULL,
    skill       TEXT NOT NULL,
    words       TEXT NOT NULL,
    price       INTEGER NOT NULL,          -- millis
    state       TEXT NOT NULL,             -- working | input-required | completed | failed | rejected
    pay_status  TEXT NOT NULL DEFAULT '',
    requirement TEXT NOT NULL DEFAULT '{}',
    payment     TEXT NOT NULL DEFAULT '',
    payer       TEXT NOT NULL DEFAULT '',
    payment_id  TEXT NOT NULL DEFAULT '',
    user_id     TEXT NOT NULL DEFAULT '',
    job_id      TEXT NOT NULL DEFAULT '',
    receipts    TEXT NOT NULL DEFAULT '[]',
    error       TEXT NOT NULL DEFAULT '',
    message     TEXT NOT NULL DEFAULT '',
    settle_tries INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
"""
# Added for the assistant flow (2026-12-14): the conversation, where this task's messages start,
# the plan waiting for payment, whether it was paid, and whether a fresh payment is being asked.
COLUMNS = {"thread_id": "TEXT NOT NULL DEFAULT ''", "start_seq": "INTEGER NOT NULL DEFAULT 0",
           "steps": "TEXT NOT NULL DEFAULT ''", "paid": "INTEGER NOT NULL DEFAULT 0",
           "reask": "INTEGER NOT NULL DEFAULT 0", "valid_before": "REAL NOT NULL DEFAULT 0",
           "gpu_s": "REAL NOT NULL DEFAULT 0"}


def init() -> None:
    with db.connect() as conn:
        conn.executescript(SCHEMA)
        have = {r[1] for r in conn.execute("PRAGMA table_info(a2a_tasks)")}
        for name, decl in COLUMNS.items():
            if name not in have:
                conn.execute(f"ALTER TABLE a2a_tasks ADD COLUMN {name} {decl}")


# --------------------------------------------------------------------------- skills + tools

def _skill_files() -> dict[str, dict]:
    from app import jobskills
    out = {}
    for name in A2A_SKILLS:
        body = jobskills.file_bytes(name)
        if body is None:
            log.warning("a2a: job skill %s is missing", name)
            continue
        fm = jobskills.frontmatter(body)
        out[name] = {"front": fm, "body": body.decode("utf-8")}
    return out


def allowed_tools() -> set[str]:
    from app import agent
    names = set(agent.tools())
    found = set(ALWAYS_TOOLS)
    for s in _skill_files().values():
        found |= {w for w in re.findall(r"\b[a-z][a-z0-9_]+\b", s["body"]) if w in names}
    return found & names


# --------------------------------------------------------------------------- prices

def millis_per_gpu_second() -> float:
    """USD per GPU-second in millis of BB (1 BB = 1 USD = 1000 millis)."""
    return BOX_KW * EUR_PER_KWH * USD_PER_EUR / 3600 * 1000


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def step_gpu_seconds(tool: str, args: dict) -> float:
    a = args if isinstance(args, dict) else {}
    if tool == "generate_image":
        return IMAGE_S.get(str(a.get("model") or ""), IMAGE_S["minimax-h3-image"])
    if tool in ("edit_picture", "use_picture"):
        return IMAGE_S["minimax-h3-image"]
    if tool == "generate_speech":
        takes = max(1, int(_num(a.get("takes"), 1)))
        return takes * (SPEECH_LOAD_S + len(str(a.get("text") or "")) / CHARS_PER_S)
    if tool == "generate_music":
        task = str(a.get("task") or "custom")
        rate = SONG_RATE.get(str(a.get("model") or "ace-step"), SONG_RATE["ace-step"])
        if task in ("describe", "custom"):
            return (LYRICS_S if task == "describe" else 0) + \
                rate * _num(a.get("duration"), SONG_S)
        if task == "my_voice":            # clean + tune, qwen4, then three takes of the band
            return SEPARATE_S + LYRICS_S + 3 * BAND_RATE * SOURCE_S
        if task == "extract":
            return SEPARATE_S + rate * SOURCE_S
        return rate * (SOURCE_S + _num(a.get("add_seconds"), 0))
    if tool == "make_video":
        name = str(a.get("filename") or "").lower()
        if name.endswith((".mp4", ".mov", ".webm")):
            return RESTYLE_S
        secs = min(15.0, max(1.0, _num(a.get("seconds"), 10)))
        has_picture = bool(a.get("image_id") or a.get("file") or a.get("base64"))
        return (0 if has_picture else FIRST_FRAME_S) + VIDEO_S_PER_S * secs
    if tool == "render_video":
        return FIRST_FRAME_S + VIDEO_S_PER_S * 10
    if tool in ("sing_song", "resing_song", "speak_as_voice"):
        return VOICE_JOB_S
    return OTHER_HEAVY_S


def price_for_gpu(gpu_s: float) -> int:
    """At cost in whole millis; Batiyao's fee (rounded down) added only when it bites."""
    cost = max(1, math.ceil(gpu_s * millis_per_gpu_second()))
    price = cost
    while price - (price * FEE_BP) // 10000 < cost:
        price += 1
    return price


def _bb(millis: int) -> str:
    return f"{millis / 1000:g} BuckBuck"


def _typical() -> str:
    def p(steps):
        return _bb(price_for_gpu(PLAN_S + JUDGE_S + sum(step_gpu_seconds(t, a) for t, a in steps)))
    return (f"a picture about {p([('generate_image', {})])}, a song about "
            f"{p([('generate_music', {'task': 'describe'})])}, a 10 s video about "
            f"{p([('make_video', {'seconds': 10})])}")


# --------------------------------------------------------------------------- the card

def _key() -> str:
    return os.environ.get("STUDIO_X402_VERIFIER_KEY", "").strip()


def _base(request: Request) -> str:
    base = service.base_url(request)
    proto = request.headers.get("x-forwarded-proto")
    host = request.headers.get("host", "")
    if base.startswith("http://") and (proto == "https" or not host.split(":")[0] in
                                       ("localhost", "127.0.0.1") and "." in host):
        base = "https://" + base[len("http://"):]   # behind the Cloudflare tunnel
    return base


def card(base: str) -> dict:
    """Built from the live job skills and cost model, so it follows the studio by itself
    (owner 2026-12-14: keep the client agent current). Batiyao re-reads it on "Check card again";
    new skills go to its admin."""
    skills = []
    for name, s in _skill_files().items():
        fm = s["front"]
        meta = fm.get("metadata") or {}
        asks = [a.strip() for a in str(meta.get("batiyao-asks") or "").split(";") if a.strip()]
        desc = str(fm.get("description") or "").strip()
        if meta.get("batiyao-takes"):
            desc += f" Takes {meta['batiyao-takes']}."
        skills.append({"id": name, "name": name.replace("-", " ").capitalize()[:80],
                       "description": desc[:600], "examples": asks[:5], "tags": ["media"],
                       "inputModes": IN_MODES,
                       "outputModes": ["text/plain", "image/png", "audio/mpeg", "video/mp4"]})
    return {
        "name": "Story Studio",
        "description": ("Story Studio's own assistant makes pictures, spoken audio, songs and short "
                        "videos, and changes your photos and songs. A planner (Qwen4) reads your "
                        "request, picks the best model for it and tells you its plan and price "
                        "before you pay. Priced at cost, the GPU electricity at Irish rates: "
                        f"{_typical()}. You pay only when everything is made.")[:600],
        "iconUrl": f"{base}/static/agent-icon.png",
        "url": f"{base}/a2a",
        "version": "2.0.0",
        "protocolVersion": "0.3.0",
        "preferredTransport": "JSONRPC",
        "provider": {"organization": "Story Studio", "url": base},
        "capabilities": {
            "streaming": False, "pushNotifications": False,
            "extensions": [{"uri": X402_URI, "description": "Paid in BuckBuck through Batiyao.",
                            "required": True}]},
        "defaultInputModes": IN_MODES,
        "defaultOutputModes": ["text/plain", "image/png", "audio/mpeg", "video/mp4"],
        "skills": skills[:30],
    }


@router.api_route("/.well-known/agent-card.json", methods=["GET", "HEAD"])
@router.api_route("/.well-known/agent.json", methods=["GET", "HEAD"])
async def agent_card(request: Request):
    return JSONResponse(card(_base(request)), headers={"Cache-Control": "public, max-age=300",
                                                       "Access-Control-Allow-Origin": "*"})


# --------------------------------------------------------------------------- JSON-RPC

def _rpc(msg_id, result=None, error=None) -> dict:
    out = {"jsonrpc": "2.0", "id": msg_id}
    out["error" if error else "result"] = error or result
    return out


def _err(msg_id, code: int, message: str) -> dict:
    return _rpc(msg_id, error={"code": code, "message": message})


@router.post("/a2a")
async def a2a(request: Request):
    headers = {"X-A2A-Extensions": X402_URI}
    activated = " ".join(request.headers.getlist("x-a2a-extensions") +
                         request.headers.getlist("a2a-extensions"))
    try:
        msg = await request.json()
    except ValueError:
        return JSONResponse(_err(None, -32700, "not JSON"), headers=headers)
    msg_id = msg.get("id") if isinstance(msg, dict) else None
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not msg.get("method"):
        return JSONResponse(_err(msg_id, -32600, "not a JSON-RPC 2.0 request"), headers=headers)
    if X402_URI not in activated:
        return JSONResponse(_err(msg_id, -32600, f"this agent requires the {X402_URI} extension "
                                                 "(X-A2A-Extensions header)"), headers=headers)
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    base = _base(request)
    try:
        if msg["method"] == "message/send":
            result = await _send(params, base)
        elif msg["method"] == "tasks/get":
            result = await _get(params, base)
        else:
            return JSONResponse(_err(msg_id, -32601, f"method {msg['method']} is not supported; "
                                                     "use message/send or tasks/get"),
                                headers=headers)
    except LookupError as exc:
        return JSONResponse(_err(msg_id, -32001, str(exc) or "task not found"), headers=headers)
    except ValueError as exc:
        return JSONResponse(_err(msg_id, -32602, str(exc)), headers=headers)
    except Exception:                                                     # noqa: BLE001
        log.exception("a2a %s failed", msg["method"])
        return JSONResponse(_err(msg_id, -32603, "the studio hit an internal error"),
                            headers=headers)
    return JSONResponse(_rpc(msg_id, result), headers=headers)


def _row(task_id: str):
    return db.one("SELECT * FROM a2a_tasks WHERE id=?", (task_id,))


def _update(task_id: str, **fields) -> None:
    fields["updated_at"] = db.now()
    cols = ", ".join(f"{k}=?" for k in fields)
    db.run(f"UPDATE a2a_tasks SET {cols} WHERE id=?", (*fields.values(), task_id))


async def _send(params: dict, base: str) -> dict:
    message = params.get("message")
    if not isinstance(message, dict):
        raise ValueError("params.message is required")
    meta = message.get("metadata") if isinstance(message.get("metadata"), dict) else {}
    task_id = message.get("taskId")
    if task_id:
        row = _row(str(task_id))
        if row is None:
            raise LookupError(f"task {task_id} not found")
        if meta.get("x402.payment.status") == "payment-submitted":
            return await _paid(row, meta.get("x402.payment.payload"), base)
        if meta.get("x402.payment.status") == "payment-rejected":
            _update(row["id"], state="canceled", pay_status="payment-rejected", steps="",
                    message="No payment was made, so nothing was made.")
            return _task(_row(row["id"]), base)
        if row["state"] == "input-required" and row["thread_id"]:
            return await _answer(row, message, base)
        return _task(await _advance(row), base)
    return await _new(message, meta, base)


async def _answer(row, message: dict, base: str) -> dict:
    """The person's answer to our question (Batiyao §2.2, 2026-12-14), or new words sent instead
    of paying (the quote is dropped and the assistant plans again). Same task, same conversation."""
    from app import agent, agentfiles
    words = _words(message)
    try:
        files = await _file_parts(message)
    except (ValueError, HTTPException) as exc:
        _update(row["id"], message=f"{getattr(exc, 'detail', exc)}. Please send it again.")
        return _task(_row(row["id"]), base)
    if not words and not files:
        return _task(row, base)
    if words:
        refusal = await _unsafe(words)
        if refusal:
            _update(row["id"], state="rejected", pay_status="", steps="", message=refusal)
            return _task(_row(row["id"]), base)
    thread = agent._thread(row["thread_id"])
    user = agent.load_user(thread["user_id"])
    file_ids = []
    for name, mime, raw in files:
        try:
            file_ids.append(agentfiles.save_bytes(user.id, thread["id"], name, mime, raw)["id"])
        except HTTPException as exc:
            _update(row["id"], message=f"{exc.detail}. Please send another file.")
            return _task(_row(row["id"]), base)
    _update(row["id"], state="working", steps="", error="",
            pay_status=row["pay_status"] if row["paid"] else "",
            requirement=row["requirement"] if row["paid"] else "{}",
            message="Got it. Planning with your answer.")
    await agent._say(user, thread, words or "(sent files)", file_ids)
    return _task(await _wait(row["id"]), base)


def _words(message: dict) -> str:
    parts = message.get("parts") if isinstance(message.get("parts"), list) else []
    return "\n".join(str(p.get("text") or "") for p in parts
                     if isinstance(p, dict) and p.get("kind", "text") == "text").strip()


async def _file_parts(message: dict) -> list[tuple[str, str, bytes]]:
    """A2A FileParts (inline bytes or an https uri). Batiyao sends text only today; other A2A
    clients may send files."""
    from app import mcp
    out = []
    limit = cfg.AGENT_UPLOAD_MB * 1024 * 1024
    for p in message.get("parts") or []:
        if not isinstance(p, dict) or p.get("kind") != "file":
            continue
        f = p.get("file") if isinstance(p.get("file"), dict) else {}
        name, mime = str(f.get("name") or "file"), str(f.get("mimeType") or "")
        if f.get("bytes"):
            try:
                raw = base64.b64decode(str(f["bytes"]))
            except ValueError:
                raise ValueError(f"{name}: the file's bytes are not valid base64")
        elif f.get("uri"):
            n, ctype, raw = await mcp._fetch_public(str(f["uri"]), limit)
            name, mime = (name if name != "file" else n), (mime or ctype)
        else:
            continue
        out.append((name, mime, raw))
    return out[:8]


def _guest() -> auth.User:
    row = db.one("SELECT * FROM users WHERE username=? COLLATE NOCASE", (GUEST,))
    if row is None:
        uid = auth.create_user(GUEST, secrets.token_urlsafe(32), expires_at=None,
                               note="Batiyao A2A: holds a conversation until someone pays")
        db.run("UPDATE users SET unlimited=1 WHERE id=?", (uid,))
        row = db.one("SELECT * FROM users WHERE id=?", (uid,))
    return auth.User(id=row["id"], username=row["username"], role=row["role"],
                     expires_at=row["expires_at"])


def is_guest(user_id: str) -> bool:
    row = db.one("SELECT username FROM users WHERE id=?", (user_id,))
    return bool(row and row["username"].lower() == GUEST)


async def _new(message: dict, meta: dict, base: str) -> dict:
    from app import agent, agentfiles
    words = _words(message)
    tid, ctx = db.new_id("a2t"), str(message.get("contextId") or db.new_id("a2c"))
    now = db.now()

    def made(state, msg, **extra):
        # pay_status set explicitly: the table made on 2026-12-14 morning defaults it to
        # 'payment-required', which turned every question into a price ask.
        db.run("INSERT INTO a2a_tasks (id, context_id, skill, words, price, state, pay_status, "
               "requirement, message, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
               (tid, ctx, str(meta.get("batiyao.skill") or "assistant"), words[:MAX_WORDS], 0,
                state, "", "{}", msg, now, now))
        if extra:
            _update(tid, **extra)
        return _task(_row(tid), base)

    try:
        files = await _file_parts(message)
    except (ValueError, HTTPException) as exc:
        return made("rejected", f"{getattr(exc, 'detail', exc)}. Nothing was charged.")
    if not words and not files:
        return made("rejected", "Tell me what to make: a picture, spoken audio, a song or a short "
                                "video, and what it should be.")
    if len(words) > MAX_WORDS:
        return made("rejected", f"That is too long for one request (over {MAX_WORDS:,} "
                                "characters). Nothing was charged.")
    if not _key() or not cfg.BATIYAO_CLIENT_ID:
        return made("rejected", "Story Studio is not taking paid requests yet. Nothing was "
                                "charged.")
    if words:
        refusal = await _unsafe(words)
        if refusal:
            return made("rejected", refusal)
    # Whose conversation: every Batiyao request names its payer (§2.2, 2026-12-14), so the work
    # lives in that person's own account from the first message; others start as the guest.
    payer = str(meta.get("batiyao.payer") or "")
    owner = _payer_user(payer) if payer.startswith("bp_") else _guest()
    thread = None
    if message.get("contextId"):
        prev = db.one("SELECT thread_id FROM a2a_tasks WHERE context_id=? AND thread_id!='' "
                      "ORDER BY created_at DESC LIMIT 1", (ctx,))
        thread = agent._thread(prev["thread_id"]) if prev else None
        if thread is not None and thread["user_id"] != owner.id:
            if is_guest(thread["user_id"]) and not is_guest(owner.id):
                db.run("UPDATE agent_threads SET user_id=? WHERE id=?", (owner.id, thread["id"]))
                db.run("UPDATE agent_files SET user_id=? WHERE thread_id=?",
                       (owner.id, thread["id"]))
            else:
                thread = None           # someone else's conversation: never continue it
    if thread is None:
        thread_id = db.new_id("thr")
        db.run("INSERT INTO agent_threads (id, user_id, title, status, base_url, created_at, "
               "updated_at) VALUES (?,?,?,?,?,?,?)",
               (thread_id, owner.id, ("Batiyao: " + " ".join(words.split()))[:70] or "Batiyao",
                "idle", base, now, now))
        thread = agent._thread(thread_id)
    file_ids = []
    for name, mime, raw in files:
        try:
            file_ids.append(agentfiles.save_bytes(owner.id, thread["id"], name, mime, raw)["id"])
        except HTTPException as exc:
            return made("rejected", f"{exc.detail}. Nothing was charged.")
    start = db.one("SELECT COALESCE(MAX(seq), 0) AS s FROM agent_messages")["s"]
    made("working", "Reading your request and planning it with Qwen4.",
         thread_id=thread["id"], start_seq=start, gpu_s=JUDGE_S, user_id=owner.id)
    await agent._say(owner, agent._thread(thread["id"]), words or "(sent files)", file_ids)
    return _task(await _wait(tid), base)


async def _unsafe(words: str) -> str:
    """"" when the words are fine for a family app, else the refusal to send."""
    try:
        verdict = await asyncio.wait_for(_judge(words), timeout=35)
    except (asyncio.TimeoutError, RuntimeError, httpx.HTTPError) as exc:
        # A busy card or a cold load must not turn a person away (2026-12-14, Batiyao task
        # a2t_a3903608 refused while the GPU rendered): the planner applies the same rule
        # (planner_rules 5) and refuses with no steps, so nothing unsafe is made or charged.
        log.warning("a2a judge unavailable (%s); the planner checks instead", exc)
        return ""
    if not verdict.get("family_safe", False):
        return ("I can't make that: everything here has to be fine for everyone, children "
                "included. Nothing was charged.")
    # The check left qwen4 on the card at a small context; the planner would wait its full 90 s
    # for room and reload anyway. Free it now (as lyricist does before music).
    from app import lyricist
    await lyricist.free_card()
    return ""


async def _wait(task_id: str):
    """Up to REPLY_BUDGET for the plan, the price or the result; then `working` (Batiyao asks
    again every ~30 s, and pays a price asked later just the same)."""
    end = time.monotonic() + REPLY_BUDGET
    row = _row(task_id)
    while time.monotonic() < end:
        row = await _advance(_row(task_id))
        if row["state"] != "working":
            break
        await asyncio.sleep(1.5)
    return row


JUDGE_SCHEMA = {"type": "object", "properties": {"family_safe": {"type": "boolean"}},
                "required": ["family_safe"]}


async def _judge(words: str) -> dict:
    from app import lyricist
    system = ("You read one request sent to Story Studio by a person on Batiyao, a family app "
              "that children use too. family_safe: true unless what it asks to be MADE has "
              "sexual content or nudity, gore or graphic violence, hate or slurs, swearing, "
              "drugs, self-harm, or real people shown in a harmful or deceptive way. Sad, "
              "scary-for-kids or action themes are fine.")
    return await lyricist._ask(system, words[:3000], JUDGE_SCHEMA, 0.0)


# --------------------------------------------------------------------------- hooks for agent.py

def _open_task(thread_id: str):
    return db.one("SELECT * FROM a2a_tasks WHERE thread_id=? AND state IN "
                  "('working','input-required') ORDER BY created_at DESC LIMIT 1", (thread_id,))


def planner_rules(thread_id: str) -> str:
    """Extra planner rules for a conversation that came in through A2A ("" otherwise)."""
    if not db.one("SELECT 1 FROM a2a_tasks WHERE thread_id=?", (thread_id,)):
        return ""
    tools = ", ".join(sorted(allowed_tools()))
    return f"""

THIS CONVERSATION CAME FROM A PERSON ON BATIYAO, through the studio's paid agent (A2A). Rules here:
1. Plan the WHOLE job in your FIRST plan: every GPU step, chained with step references. The person
   sees your reply and the price of exactly those steps and pays before they run; later rounds
   only check and fix. Never add work they did not ask for.
2. Pick the model that fits THIS request best (each tool's description says what its models are
   for) and say in your reply, in one or two short sentences, what you will make, with which
   model, and why.
3. Prefer sensible defaults (shape, length, voice, style, language) and say which you chose.
   Ask ONE short question (state "ask", no steps) only when something essential is missing and
   no default would do, e.g. a photo to change when none was sent. Their answer comes back
   here. Don't end a finished answer with "let me know..." invitations.
4. Only these tools here: {tools}. Episodes, podcasts and productions are not offered through
   Batiyao yet: if that is what they want, say so and do nothing.
5. Everything must be fine for children: if what they ask to be MADE has sexual content or
   nudity, gore, hate, swearing, drugs or self-harm, refuse kindly with no steps. A follow-up continues this conversation: use earlier
   results from it when they ask ("now make it a video" = animate the picture made above).
   Files they send are listed as F1, F2...; use them. Links in your reply are not needed (the
   files go to them). Each request is quoted and paid on its own.
6. Talk to a person, not a developer: never name tools, models' internal ids or the studio's
   website (they have no account there). Name a model by its plain name ("H3-Image").
"""


def blocked(thread_id: str, tool: str) -> str | None:
    """Why `tool` can't run in this conversation, or None."""
    if db.one("SELECT 1 FROM a2a_tasks WHERE thread_id=?", (thread_id,)) and \
            tool not in allowed_tools():
        return (f"{tool} is not offered through Batiyao yet; use only the media tools in the "
                "rules above")
    return None


def gate(thread_id: str, steps: list[dict], reply: str) -> bool:
    """Called by agent._turn before it runs a plan. True = stop here: the plan's GPU steps wait
    for payment (the task now asks for it)."""
    from app import agent
    if not db.one("SELECT 1 FROM a2a_tasks WHERE thread_id=?", (thread_id,)):
        return False                                   # not an A2A conversation
    for s in [s for s in steps if blocked(thread_id, str(s.get("tool")))]:
        steps.remove(s)                                # never quoted, never run
        agent._post(thread_id, "note", blocked(thread_id, str(s.get("tool"))))
    heavy = [s for s in steps if _costs_gpu(str(s.get("tool")))]
    if not heavy:
        return False
    row = _open_task(thread_id)
    if row is None or row["state"] != "working":
        # No request open for this conversation (a later check-in): GPU work needs one.
        agent._post(thread_id, "note", "No paid request is open here, so no GPU work runs.")
        return True
    if row["paid"]:
        return False
    gpu = row["gpu_s"] + PLAN_S + sum(step_gpu_seconds(s.get("tool"), s.get("args") or {})
                                      for s in heavy)
    price = price_for_gpu(gpu)
    req = {"scheme": SCHEME, "network": NETWORK, "asset": ASSET,
           "maxAmountRequired": str(price), "payTo": cfg.BATIYAO_CLIENT_ID,
           "resource": f"{agent._thread(thread_id)['base_url']}/a2a/tasks/{row['id']}",
           "description": (" ".join(reply.split()) or "Story Studio job")[:200],
           "mimeType": "application/octet-stream", "maxTimeoutSeconds": MAX_TIMEOUT,
           "extra": {"name": "BuckBuck", "decimals": 3, "gpu_seconds": round(gpu)}}
    minutes = max(1, round(gpu / 60))
    text = (f"{reply.strip()}\n\nPrice: {_bb(price)}, at cost: about {minutes} minute"
            f"{'s' if minutes != 1 else ''} of GPU time, the electricity at Irish rates. You pay "
            "only when everything is made.").strip()
    _update(row["id"], state="input-required", pay_status="payment-required", price=price,
            requirement=json.dumps(req), steps=json.dumps(steps), gpu_s=gpu, message=text)
    agent._post(thread_id, "note", f"Waiting for payment of {_bb(price)} before the GPU steps.")
    log.info("a2a task %s: plan of %d GPU step(s) quoted at %s millis (%.0f GPU-s)", row["id"],
             len(heavy), price, gpu)
    return True


def _costs_gpu(tool: str) -> bool:
    """HEAVY, or anything that is not read-only: a tool missing from agent.HEAVY must never run
    unpaid (make_video was, until 2026-12-14)."""
    from app import agent, mcp
    if tool in agent.HEAVY:
        return True
    spec = (mcp._BY_NAME.get(tool) or {}).get("spec") or {}
    return not (spec.get("annotations") or {}).get("readOnlyHint", tool in agent.tools()
                                                    and tool not in mcp._BY_NAME)


def take_approved(thread_id: str) -> list[dict] | None:
    """The paid plan, once: agent._turn runs it unchanged instead of planning again."""
    row = _open_task(thread_id)
    if row is None or not row["paid"] or not row["steps"]:
        return None
    _update(row["id"], steps="")
    return json.loads(row["steps"])


# --------------------------------------------------------------------------- payment

def _requirement(row) -> dict:
    return json.loads(row["requirement"] or "{}")


def _receipts(row) -> list:
    return json.loads(row["receipts"] or "[]")


async def _verifier(path: str, row) -> dict:
    body = {"x402Version": 1, "paymentPayload": json.loads(row["payment"]),
            "paymentRequirements": _requirement(row)}
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(f"{cfg.BATIYAO_API}/x402/{path}", json=body,
                                 auth=(cfg.BATIYAO_CLIENT_ID, _key()))
    if resp.status_code in (401, 404):
        log.error("x402 %s: HTTP %s -- %s", path, resp.status_code,
                  "client id or Verifier key wrong" if resp.status_code == 401
                  else "suppliers switched off")
        return {"isValid": False, "success": False,
                "invalidReason": "supplier_not_active", "errorReason": "supplier_not_active"}
    resp.raise_for_status()
    return resp.json()


def _payer_user(payer: str) -> auth.User:
    """The payer's own studio account, made on first payment: their work stays apart from
    everyone else's. No usable password."""
    row = db.one("SELECT user_id FROM a2a_payers WHERE payer=?", (payer,))
    if row:
        uid = row["user_id"]
    else:
        name = "bt-" + payer.removeprefix("bp_")[:10].lower()
        while db.one("SELECT 1 FROM users WHERE username=? COLLATE NOCASE", (name,)):
            name = "bt-" + secrets.token_hex(5)
        uid = auth.create_user(name, secrets.token_urlsafe(32), expires_at=None,
                               note="Batiyao x402 payer (A2A)")
        db.run("INSERT INTO a2a_payers (payer, user_id, created_at) VALUES (?,?,?)",
               (payer, uid, db.now()))
    u = db.one("SELECT * FROM users WHERE id=?", (uid,))
    return auth.User(id=u["id"], username=u["username"], role=u["role"],
                     expires_at=u["expires_at"])


def _fail(task_id: str, code: str, msg: str, receipt: dict | None = None,
          state: str = "failed") -> None:
    row = _row(task_id)
    rec = _receipts(row) + ([receipt] if receipt else [])
    _update(task_id, state=state, pay_status="payment-failed", error=code,
            receipts=json.dumps(rec), message=msg)


async def _paid(row, payload, base: str) -> dict:
    from app import agent
    if row["state"] != "input-required" or row["pay_status"] != "payment-required":
        return _task(await _advance(row), base)       # a repeat: where the task stands
    if not isinstance(payload, dict):
        _fail(row["id"], "INVALID_SIGNATURE", "The payment could not be read. Nothing was "
                                              "charged.", state="input-required")
        return _task(_row(row["id"]), base)
    auth_ = ((payload.get("payload") or {}).get("authorization") or {})
    payer, pid = str(auth_.get("payer") or ""), str(auth_.get("paymentId") or "")
    _update(row["id"], payment=json.dumps(payload), payer=payer, payment_id=pid,
            pay_status="payment-submitted", settle_tries=0,
            valid_before=_num(auth_.get("validBefore"), db.now() + MAX_TIMEOUT))
    row = _row(row["id"])
    try:
        v = await _verifier("verify", row)
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("x402 verify for %s failed: %s", row["id"], exc)
        _fail(row["id"], "SETTLEMENT_FAILED", "Batiyao could not check the payment just now. "
                                              "Nothing was charged; try again.",
              {"success": False, "errorReason": "verify_unreachable", "network": NETWORK},
              state="input-required")
        _update(row["id"], pay_status="payment-required")
        return _task(_row(row["id"]), base)
    if not v.get("isValid"):
        reason = str(v.get("invalidReason") or "invalid")
        _fail(row["id"], REASONS.get(reason, "INVALID_SIGNATURE"),
              f"The payment was not accepted ({reason.replace('_', ' ')}). Nothing was charged.",
              {"success": False, "errorReason": reason, "network": NETWORK,
               "payer": v.get("payer") or payer})
        return _task(_row(row["id"]), base)
    if row["reask"]:
        # The work is already done (the first authorization ran out while it was made): take
        # this payment now and hand the files over.
        _update(row["id"], state="working", pay_status="payment-verified")
        return _task(await _settle(_row(row["id"])), base)
    user = _payer_user(str(v.get("payer") or payer))
    if is_guest(agent._thread(row["thread_id"])["user_id"]):
        db.run("UPDATE agent_threads SET user_id=? WHERE id=?", (user.id, row["thread_id"]))
        db.run("UPDATE agent_files SET user_id=? WHERE thread_id=?", (user.id, row["thread_id"]))
    _update(row["id"], state="working", pay_status="payment-verified", paid=1, user_id=user.id,
            message="Payment checked. Making it now.")
    log.info("a2a task %s: paid plan runs for %s, %s millis", row["id"], user.username,
             row["price"])
    agent._queue_turn(row["thread_id"], "the person paid for your plan: it runs now, unchanged")
    return _task(await _wait(row["id"]), base)


# --------------------------------------------------------------------------- following the work

def _deliverables(row) -> list[tuple[str, str]]:
    """(kind, id) of everything this task's steps made, oldest first, without repeats."""
    out: list[tuple[str, str]] = []
    for r in db.query("SELECT meta FROM agent_messages WHERE thread_id=? AND seq>? AND "
                      "role='step' ORDER BY seq", (row["thread_id"], row["start_seq"])):
        meta = json.loads(r["meta"] or "{}")
        if meta.get("status") not in ("ok", "fixed"):
            continue
        res = meta.get("result") if isinstance(meta.get("result"), dict) else {}
        tool = meta.get("tool")
        for kind, key in (("image", "image_id"), ("speech", "speech_id"),
                          ("music", "music_id")):
            if res.get(key):
                out.append((kind, str(res[key])))
        if res.get("project_id") and tool in ("make_video", "render_video", "get_status"):
            out.append(("project", str(res["project_id"])))
    seen, uniq = set(), []
    for k in out:
        if k not in seen:
            seen.add(k)
            uniq.append(k)
    return uniq


async def _job(kind: str, jid: str, user_id: str, base: str) -> dict:
    """{status: running|succeeded|failed, url, message, progress, eta, queue} for one job."""
    from app import images, mcp, music, speech
    user = auth.User(id=user_id, username="", role="user", expires_at=None)
    try:
        if kind == "image":
            v = mcp._image_view(await images.refresh(jid), base)
            url = v.get("image_url")
        elif kind == "speech":
            v = mcp._speech_view(speech.owned(user, jid), base)
            url = v.get("audio_url")
        elif kind == "music":
            v = mcp._music_view(music.owned(user, jid), base)
            url = v.get("audio_url")
        else:
            project = db.one("SELECT * FROM projects WHERE id=?", (jid,))
            if project is None:
                return {"status": "failed", "error": "the video is gone"}
            await mcp._ensure_mix(project)
            v = mcp._status(jid, base)
            url = v.get("video_url")
    except HTTPException as exc:
        return {"status": "failed", "error": str(exc.detail)}
    st = v.get("status")
    if st in ("failed", "cancelled", "canceled"):
        return {"status": "failed", "error": v.get("error") or st}
    if st == "succeeded" and url:
        return {"status": "succeeded", "url": url}
    return {"status": "running", "message": v.get("message") or "", "progress": v.get("progress"),
            "eta": v.get("eta_seconds"), "queue": v.get("queue_position")}


def _replies(row) -> str:
    """The assistant's LAST word in this task (its report), not the plan it quoted with."""
    rows = db.query("SELECT content FROM agent_messages WHERE thread_id=? AND seq>? AND "
                    "role='assistant' AND content!='' ORDER BY seq DESC LIMIT 1",
                    (row["thread_id"], row["start_seq"]))
    text = rows[0]["content"].strip() if rows else ""
    # Our own links stay out of the text: Batiyao keeps the files and people open its copy.
    return re.sub(r"\(?https?://\S+\)?", "", text).strip()


def _progress(thread, jobs: list[tuple[str, str, dict]]) -> tuple[str, dict]:
    st = thread["status"]
    if st == "queued":
        return ("Waiting for the planner to start" + (": " + thread["activity"]
                if thread["activity"] and "waiting for the planner" not in thread["activity"]
                else "") + ".", {"stage": "queued"})
    if st == "planning":
        return "Qwen4 is planning your request.", {"stage": "planning"}
    lines, info = [], {"stage": "making"}
    running = [(k, i, j) for k, i, j in jobs if j["status"] == "running"]
    done = sum(1 for _, _, j in jobs if j["status"] == "succeeded")
    for k, _, j in running:
        bits = [f"making the {WHAT.get(k, k)}"]
        if j.get("queue"):
            bits.append(f"number {j['queue']} in the queue")
        if isinstance(j.get("progress"), (int, float)) and j["progress"]:
            bits.append(f"{int(j['progress'])}% done")
        if j.get("eta"):
            bits.append(f"about {max(1, round(j['eta'] / 60))} min left")
        elif j.get("message"):
            bits.append(j["message"])
        lines.append(", ".join(bits))
        info.update({k2: j[k2] for k2 in ("progress", "eta", "queue") if j.get(k2)})
    if st == "executing" and not lines:
        act = thread["activity"] or ""
        m = re.match(r"step (\d+) of (\d+)", act)
        lines.append(f"running the plan: step {m.group(1)} of {m.group(2)}" if m
                     else "running the plan")
    head = f"{done} of {len(jobs)} ready. " if jobs else ""
    return (head + "; ".join(lines)).strip().capitalize() + ".", info


_locks: dict[str, asyncio.Lock] = {}


async def _advance(row):
    """Move a working task on from the assistant's state. Safe to call from anywhere."""
    from app import agent
    if row is None or row["state"] != "working" or not row["thread_id"]:
        return row
    lock = _locks.setdefault(row["id"], asyncio.Lock())
    if lock.locked():
        return row
    async with lock:
        row = _row(row["id"])
        if row["state"] != "working":
            return row
        thread = agent._thread(row["thread_id"])
        if thread is None:
            _fail(row["id"], "SETTLEMENT_FAILED", "The conversation was removed. Nothing was "
                                                  "charged.")
            return _row(row["id"])
        if row["paid"] and row["steps"]:
            # Paid, and the plan hasn't started: the turn that stopped at the gate may have set
            # the conversation idle AFTER we queued it (Batiyao pays within a second). Queue it
            # again; take_approved hands the plan over exactly once.
            if thread["status"] in ("idle", "stopped", "watching"):
                agent._queue_turn(row["thread_id"], "the person paid for your plan: it runs now, "
                                                    "unchanged")
            text = "Payment checked. Starting the plan."
            if row["message"] != text:
                _update(row["id"], message=text)
            return _row(row["id"])
        base = thread["base_url"] or cfg.PUBLIC_URL or "https://studio.abhinava.xyz"
        owner = thread["user_id"]
        jobs = [(k, i, await _job(k, i, owner, base)) for k, i in _deliverables(row)]
        busy = thread["status"] in ("queued", "planning", "executing") or \
            any(j["status"] == "running" for _, _, j in jobs)
        if busy:
            text, info = _progress(thread, jobs)
            if row["message"] != text:
                _update(row["id"], message=text)
            _progress_info[row["id"]] = info
            return _row(row["id"])
        if thread["status"] == "watching":
            return row                      # a review is coming; the watcher re-queues it
        reply = _replies(row)
        last = db.one("SELECT meta FROM agent_messages WHERE thread_id=? AND seq>? AND "
                      "role='assistant' AND content!='' ORDER BY seq DESC LIMIT 1",
                      (row["thread_id"], row["start_seq"]))
        if last and json.loads(last["meta"] or "{}").get("state") == "ask" and \
                not (row["paid"] and jobs and all(j["status"] == "succeeded" for _, _, j in jobs)):
            # A question for the person: Batiyao shows it and sends the answer back into this
            # task (§2.2). No price yet.
            _update(row["id"], state="input-required", message=reply or "One question first.")
            return _row(row["id"])
        if not row["paid"]:
            # Ended without GPU work: an answer, or a refusal. Free.
            _update(row["id"], state="completed", pay_status="",
                    message=reply or "Nothing to make for that request. Nothing was charged.")
            return _row(row["id"])
        made = [(k, i) for k, i, j in jobs if j["status"] == "succeeded"]
        latest: dict[str, str] = {}
        for k, _, j in jobs:
            latest[k] = j["status"]
        if made and all(s == "succeeded" for s in latest.values()):
            _update(row["id"], message=reply or "Here it is.")
            if db.now() > row["valid_before"] - 15:
                # The first authorization ran out while the work was made: ask again (Batiyao
                # pays a later ask from the allowance), then settle and hand the files over.
                _update(row["id"], state="input-required", pay_status="payment-required",
                        reask=1, message=(reply + "\n\n" if reply else "") +
                        f"It's ready. Taking the payment of {_bb(row['price'])} to hand it over.")
                return _row(row["id"])
            return await _settle(_row(row["id"]))
        failed = [WHAT.get(k, k) for k, s in latest.items() if s != "succeeded"]
        _update(row["id"], state="completed", pay_status="payment-failed",
                error="SETTLEMENT_FAILED",
                message=((reply + "\n\n") if reply else "") +
                (f"Not everything could be made ({', '.join(failed) or 'nothing came out'}), so "
                 "nothing was charged. What was made is attached."))
        return _row(row["id"])


_progress_info: dict[str, dict] = {}


async def _settle(row):
    try:
        s = await _verifier("settle", row)
    except (httpx.HTTPError, ValueError) as exc:
        s = {"success": False, "errorReason": "settlement_pending", "_why": str(exc)[:200]}
    if s.get("success"):
        rec = {k: s.get(k) for k in ("success", "transaction", "network", "payer", "amount",
                                     "fee", "net") if s.get(k) is not None}
        _update(row["id"], state="completed", pay_status="payment-completed", reask=0,
                receipts=json.dumps(_receipts(row) + [rec]))
        log.info("a2a task %s settled: %s", row["id"], rec.get("transaction"))
        return _row(row["id"])
    reason = str(s.get("errorReason") or "settlement_failed")
    tries = row["settle_tries"] + 1
    if reason == "settlement_pending" and tries < MAX_SETTLE_TRIES:
        _update(row["id"], settle_tries=tries, message="Made; taking the payment.")
        return _row(row["id"])
    if reason == "expired_payment" and not row["reask"]:
        _update(row["id"], state="input-required", pay_status="payment-required", reask=1,
                message=f"It's ready. Taking the payment of {_bb(row['price'])} to hand it over.")
        return _row(row["id"])
    _fail(row["id"], REASONS.get(reason, "SETTLEMENT_FAILED"),
          f"It was made, but the payment did not go through ({reason.replace('_', ' ')}), so "
          "nothing was charged and it can't be handed over.",
          {"success": False, "errorReason": reason, "network": NETWORK, "payer": row["payer"]})
    return _row(row["id"])


async def _get(params: dict, base: str) -> dict:
    row = _row(str(params.get("id") or ""))
    if row is None:
        raise LookupError(f"task {params.get('id')} not found")
    if row["state"] == "working" and row["pay_status"] == "payment-verified" and \
            row["settle_tries"]:
        row = await _settle(row)
    return _task(await _advance(row), base)


async def sweep_loop() -> None:
    """Finish working tasks nobody is asking about (also after a restart)."""
    while True:
        await asyncio.sleep(20)
        try:
            for row in db.query("SELECT * FROM a2a_tasks WHERE state='working' "
                                "AND updated_at > ?", (db.now() - 2 * 86400,)):
                if row["pay_status"] == "payment-verified" and row["settle_tries"]:
                    await _settle(row)
                else:
                    await _advance(row)
        except Exception:                                                 # noqa: BLE001
            log.exception("a2a sweep failed")


# --------------------------------------------------------------------------- the Task

def _task(row, base: str) -> dict:
    meta: dict = {}
    if row["state"] == "input-required" and row["pay_status"] in ("payment-required",
                                                                    "payment-failed") and \
            _requirement(row).get("maxAmountRequired"):
        meta = {"x402.payment.status": "payment-required",
                "x402.payment.required": {"x402Version": 1, "accepts": [_requirement(row)]}}
        if row["pay_status"] == "payment-failed":
            meta["x402.payment.status"] = "payment-failed"
    elif row["pay_status"]:
        meta = {"x402.payment.status": row["pay_status"]}
    if row["error"] and row["error"].isupper():
        meta["x402.payment.error"] = row["error"]
    rec = _receipts(row)
    if rec:
        meta["x402.payment.receipts"] = rec
    if row["state"] == "working" and row["id"] in _progress_info:
        meta["studio.progress"] = _progress_info[row["id"]]
    status = {"state": row["state"], "timestamp": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(row["updated_at"]))}
    out = {"kind": "task", "id": row["id"], "contextId": row["context_id"]}
    if row["state"] == "completed" and row["thread_id"] and \
            row["pay_status"] in ("payment-completed", "payment-failed", ""):
        parts = _file_parts_out(row, base)
        if parts:
            out["artifacts"] = [{"artifactId": f"{row['id']}-result", "name": "Story Studio",
                                 "parts": [{"kind": "text", "text": row["message"]}] + parts}]
    if row["message"]:
        status["message"] = {"kind": "message", "role": "agent",
                             "messageId": f"{row['id']}-{int(row['updated_at'] * 1000)}",
                             "taskId": row["id"], "contextId": row["context_id"],
                             "parts": [{"kind": "text", "text": row["message"]}],
                             **({"metadata": meta} if meta else {})}
    out["status"] = status
    if meta:
        out["metadata"] = meta
    return out


def _file_parts_out(row, base: str) -> list[dict]:
    """The finished files, as links signed now (Batiyao fetches and keeps them at once)."""
    from app import mcp
    parts = []
    for kind, jid in _deliverables(row):
        if kind == "project":
            p = db.one("SELECT * FROM projects WHERE id=?", (jid,))
            url = mcp._video_url(p, base) if p else None
            if url and db.params_of(p).get("editor"):
                from app import editor
                url = url if editor.fresh_mix(p) else None
        else:
            table = {"image": "images", "speech": "speech", "music": "music"}[kind]
            r = db.one(f"SELECT status, path FROM {table} WHERE id=?", (jid,))
            url = (base + service.signed_path(kind, jid, mcp.VIDEO_LINK_TTL)
                   if r and r["status"] == "succeeded" and r["path"] else None)
        if url:
            ext = {"image": ".png", "speech": ".mp3", "music": ".mp3", "project": ".mp4"}[kind]
            parts.append({"kind": "file", "file": {"uri": url, "mimeType": MIMES[kind],
                                                   "name": f"{WHAT[kind]}-{jid[-6:]}{ext}"}})
    return parts[:10]
