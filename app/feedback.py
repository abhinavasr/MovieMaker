"""Feedback from the people using the studio: text plus pictures (screenshots), sent from any page.

2026-12-05, the owner: "add a feedback in our studio so user can give text and image feedbacks
that we will read whenever we want to iterate on improvements". The 💬 Feedback button in the top
bar (static/feedback.js) posts here; admins read everything at /admin/feedback (or as JSON at
/admin/feedback.json, for an agent working on improvements) and mark items read or done.

Pictures are checked with PIL (a real image, not just a name) and kept as sent, in
DATA_DIR/feedback/<id>/<n>.<ext>, until an admin deletes the item.
"""
from __future__ import annotations

import io
import json
import shutil
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from app import auth, db
from app.config import cfg

router = APIRouter()

MAX_IMAGES = 5
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_TEXT = 8000
PER_DAY = 40                      # per person, so a stuck script can't fill the disk
STATUSES = ("new", "read", "done")
_EXT = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "GIF": "gif"}


def _dir(fid: str) -> Path:
    return cfg.DATA_DIR / "feedback" / fid


def _user(request: Request) -> auth.User:
    user = auth.current_user(request)
    if user is None:
        raise HTTPException(401)
    return user


def _admin(request: Request) -> auth.User:
    user = _user(request)
    if not user.is_admin:
        raise HTTPException(403, "admins only")
    return user


def _picture(data: bytes) -> str:
    """The file extension for a real PNG/JPEG/WebP/GIF, or a 400."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
    except Exception:                                          # noqa: BLE001
        raise HTTPException(400, "one of the files is not a picture")
    if fmt not in _EXT:
        raise HTTPException(400, f"pictures must be PNG, JPEG, WebP or GIF (got {fmt})")
    return _EXT[fmt]


@router.post("/api/feedback")
async def submit(request: Request, text: str = Form(""), page: str = Form(""),
                 context: str = Form("{}"), images: list[UploadFile] = File(default=[])):
    user = _user(request)
    text = (text or "").strip()
    images = [f for f in images or [] if f and f.filename is not None]
    if not text and not images:
        raise HTTPException(400, "write something or add a picture")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"please keep it under {MAX_TEXT} characters")
    if len(images) > MAX_IMAGES:
        raise HTTPException(400, f"at most {MAX_IMAGES} pictures")
    today = db.one("SELECT COUNT(*) AS n FROM feedback WHERE user_id=? AND created_at>?",
                   (user.id, time.time() - 86400))
    if today and today["n"] >= PER_DAY and not user.is_admin:
        raise HTTPException(429, "that's a lot of feedback for one day — thank you! Try again tomorrow")
    try:
        ctx = json.loads(context or "{}")
        if not isinstance(ctx, dict):
            ctx = {}
    except ValueError:
        ctx = {}
    ctx = {k: str(v)[:300] for k, v in list(ctx.items())[:20]}
    ctx["user_agent"] = (request.headers.get("user-agent") or "")[:300]
    page = (page or "")[:500]
    project_id = None
    parts = page.split("?")[0].strip("/").split("/")
    if len(parts) >= 2 and parts[0] == "edit" and parts[1].startswith("prj_"):
        project_id = parts[1]

    blobs = []
    for f in images:
        data = await f.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(400, f"each picture must be under {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
        blobs.append((data, _picture(data)))

    fid = db.new_id("fb")
    names = []
    if blobs:
        d = _dir(fid)
        d.mkdir(parents=True, exist_ok=True)
        for i, (data, ext) in enumerate(blobs, 1):
            name = f"{i}.{ext}"
            (d / name).write_bytes(data)
            names.append(name)
    now = db.now()
    db.run("INSERT INTO feedback (id, user_id, text, images, page, project_id, context, status, "
           "created_at, updated_at) VALUES (?,?,?,?,?,?,?,'new',?,?)",
           (fid, user.id, text, json.dumps(names), page, project_id, json.dumps(ctx), now, now))
    return {"ok": True, "id": fid}


def _rows(status: str = "", limit: int = 500) -> list[dict]:
    where, args = "", ()
    if status in STATUSES:
        where, args = "WHERE f.status=?", (status,)
    rows = db.query(
        "SELECT f.*, u.username FROM feedback f LEFT JOIN users u ON u.id=f.user_id "
        f"{where} ORDER BY f.created_at DESC LIMIT ?", args + (limit,))
    out = []
    for r in rows:
        out.append({
            "id": r["id"], "user": r["username"] or r["user_id"], "text": r["text"],
            "images": [f"/admin/feedback/{r['id']}/{n}" for n in json.loads(r["images"] or "[]")],
            "page": r["page"] or "", "project_id": r["project_id"],
            "context": json.loads(r["context"] or "{}"), "status": r["status"], "note": r["note"] or "",
            "created": time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["created_at"])),
            "created_at": r["created_at"],
        })
    return out


@router.get("/admin/feedback", response_class=HTMLResponse)
async def admin_page(request: Request, status: str = "new"):
    from app.main import templates
    user = _admin(request)
    counts = {r["status"]: r["n"] for r in db.query(
        "SELECT status, COUNT(*) AS n FROM feedback GROUP BY status")}
    return templates.TemplateResponse("feedback_admin.html", {
        "request": request, "user": user, "items": _rows(status if status != "all" else ""),
        "status": status, "counts": counts, "total": sum(counts.values())})


@router.get("/admin/feedback.json")
async def admin_json(request: Request, status: str = ""):
    """Everything as JSON, newest first (picture links are relative to the studio's address)."""
    _admin(request)
    return JSONResponse({"items": _rows(status)})


@router.get("/admin/feedback/{fid}/{name}")
async def admin_image(request: Request, fid: str, name: str):
    _admin(request)
    if "/" in name or ".." in name or not fid.startswith("fb_"):
        raise HTTPException(404)
    path = _dir(fid) / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@router.post("/admin/feedback/{fid}")
async def admin_update(request: Request, fid: str):
    """{status?: new|read|done, note?: str} or {delete: true}."""
    _admin(request)
    body = await request.json()
    row = db.one("SELECT id FROM feedback WHERE id=?", (fid,))
    if row is None:
        raise HTTPException(404)
    if body.get("delete"):
        db.run("DELETE FROM feedback WHERE id=?", (fid,))
        shutil.rmtree(_dir(fid), ignore_errors=True)
        return {"ok": True, "deleted": True}
    if "status" in body:
        if body["status"] not in STATUSES:
            raise HTTPException(400, "status must be new, read or done")
        db.run("UPDATE feedback SET status=?, updated_at=? WHERE id=?", (body["status"], db.now(), fid))
    if "note" in body:
        db.run("UPDATE feedback SET note=?, updated_at=? WHERE id=?",
               (str(body["note"] or "")[:2000], db.now(), fid))
    return {"ok": True}
