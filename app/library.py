"""The Library: everything a person made or brought, in one place (2026-12-05).

The owner approved the navigation research's "Library" step: three things were called "library"
(the nav's characters-only editor view, the assistant's picker, the Footage view's button), 2,885
pictures had no page at all, voices and songs lived under a separate Audio item, and podcast run
logs had no link anywhere. Now /library is a real page with tabs:
  cast      characters, places, props, styles, voices -- edited with the editor's own tools
            ("Edit the cast" opens the Library production in the editor, as /library did before)
  pictures  every finished picture, newest first, searchable by its prompt
  sounds    speech clips, songs and trained voices, with the makers (/speech, /music, /voices)
  footage   the person's own videos and photos, with the production they're in
  podcasts  podcast runs, their production and their research log
Read-only lists; making and editing stay where they were.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app import auth, db, editor, service

router = APIRouter()

TABS = (("cast", "Cast"), ("pictures", "Pictures"), ("sounds", "Voices & sounds"),
        ("footage", "Footage"), ("podcasts", "Podcasts"))
PAGE = 60


def _sign(kind: str, item_id: str, base: str) -> str:
    return base + service.stable_signed_path(kind, item_id, 24 * 3600)


def _when(ts) -> str:
    return time.strftime("%d %b %Y", time.gmtime(ts or 0))


def _cast(user, base: str) -> dict:
    rows = editor.library(user, limit=300)
    for r in rows:
        r["thumb"] = _sign("image", r["image_id"], base) if r["has_picture"] else None
    return {"mine": [r for r in rows if r["in_library"]],
            "elsewhere": [r for r in rows if not r["in_library"]]}


def _pictures(user, base: str, q: str, page: int) -> dict:
    args: tuple = (user.id,)
    where = "user_id=? AND status='succeeded' AND path IS NOT NULL"
    if q:
        where += " AND prompt LIKE ?"
        args += (f"%{q}%",)
    total = db.one(f"SELECT COUNT(*) AS n FROM images WHERE {where}", args)["n"]
    rows = db.query(f"SELECT id, prompt, width, height, model, created_at FROM images WHERE {where} "
                    "ORDER BY created_at DESC LIMIT ? OFFSET ?", args + (PAGE, page * PAGE))
    return {"total": total, "page": page, "pages": max(1, -(-total // PAGE)), "q": q,
            "rows": [{"id": r["id"], "title": (r["prompt"] or "").strip()[:160] or "Picture",
                       "url": _sign("image", r["id"], base), "when": _when(r["created_at"]),
                       "size": f"{r['width']}×{r['height']}" if r["width"] else "",
                       "model": r["model"] or ""} for r in rows]}


def _sounds(user, base: str) -> dict:
    speech = [{"id": r["id"], "title": (r["text"] or "").strip()[:140] or "Speech",
               "sub": " · ".join(x for x in (r["voice"] or "", r["language"] or "",
                                             f"{round(r['duration_s'] or 0)} s") if x),
               "url": _sign("speech", r["id"], base), "when": _when(r["created_at"])}
              for r in db.query("SELECT id, text, voice, language, duration_s, created_at FROM speech "
                                "WHERE user_id=? AND status='succeeded' AND path IS NOT NULL "
                                "ORDER BY created_at DESC LIMIT 80", (user.id,))]
    music = [{"id": r["id"], "title": r["title"] or "Song",
              "sub": f"{r['task']} · {round(r['duration_s'] or 0)} s",
              "url": _sign("music", r["id"], base), "when": _when(r["created_at"])}
             for r in db.query("SELECT id, title, task, duration_s, created_at FROM music WHERE "
                               "user_id=? AND status='succeeded' AND path IS NOT NULL "
                               "ORDER BY created_at DESC LIMIT 80", (user.id,))]
    voices = [{"id": r["id"], "name": r["name"], "status": r["status"], "when": _when(r["created_at"])}
              for r in db.query("SELECT id, name, status, created_at FROM voices WHERE user_id=? "
                                "ORDER BY created_at DESC", (user.id,))]
    return {"speech": speech, "music": music, "voices": voices}


def _footage(user) -> list[dict]:
    rows = db.query(
        "SELECT m.id, m.project_id, m.kind, m.name, m.status, m.thumb, m.created_at, p.title "
        "FROM prod_media m JOIN projects p ON p.id=m.project_id WHERE m.user_id=? "
        "AND m.kind IN ('video','photo') ORDER BY m.created_at DESC LIMIT 200", (user.id,))
    return [{"id": r["id"], "kind": r["kind"], "name": r["name"], "status": r["status"],
             "production": r["title"], "href": f"/edit/{r['project_id']}?view=footage",
             "thumb": f"/api/editor/{r['project_id']}/media/{r['id']}/thumb.jpg" if r["thumb"] else None,
             "when": _when(r["created_at"])} for r in rows]


def _podcasts(user) -> list[dict]:
    return [{"id": r["id"], "title": r["title"] or (r["topic"] or "Podcast")[:80],
             "status": r["status"], "message": r["message"] or "",
             "href": f"/edit/{r['project_id']}" if r["project_id"] else None,
             "log": f"/podcast/{r['id']}", "when": _when(r["created_at"])}
            for r in db.query("SELECT id, title, topic, status, message, project_id, created_at "
                              "FROM podcasts WHERE user_id=? ORDER BY created_at DESC LIMIT 100",
                              (user.id,))]


@router.get("/library", response_class=HTMLResponse)
async def library_page(request: Request, tab: str = "cast", q: str = "", page: int = 0):
    from app.main import templates
    user = auth.current_user(request)
    if user is None:
        return RedirectResponse("/login?next=/library", status_code=303)
    tab = tab if tab in dict(TABS) else "cast"
    base = service.base_url(request)
    ctx = {"request": request, "user": user, "tabs": TABS, "tab": tab}
    if tab == "cast":
        ctx["cast"] = _cast(user, base)
    elif tab == "pictures":
        ctx["pics"] = _pictures(user, base, q.strip()[:100], max(0, int(page)))
    elif tab == "sounds":
        ctx["sounds"] = _sounds(user, base)
    elif tab == "footage":
        ctx["footage"] = _footage(user)
    else:
        ctx["podcasts"] = _podcasts(user)
    return templates.TemplateResponse("library.html", ctx)


@router.get("/library/cast")
async def library_cast(request: Request):
    """The cast, edited with the editor's tools (what /library opened before 2026-12-05)."""
    user = auth.current_user(request)
    if user is None:
        return RedirectResponse("/login?next=/library", status_code=303)
    return RedirectResponse(f"/edit/{editor.library_project(user)}", status_code=303)
