"""Reviewing a production's scene pictures -- by the studio's own judge AND by outside agents.

2026-12-05, the owner (after EP04): "we need to provide the controls ... we do need the external
llms to look at our work and critique time to time", and of our own judge, which had seen scene
5's failure and kept the picture anyway: "then we are doing crappy job!". Also: keep it cheap in
the outside agent's tokens.

So:
  * review(pid)      -> ONE contact sheet of every scene + the judge's verdict on each picture in
                        place (kept on the shot by shotpics.judge) + a CONTINUITY check of the whole
                        sequence against the cast cards (the judge only ever saw one picture at a
                        time: Vikata's build and Sankata's look drifting between scenes went unseen).
                        Missing verdicts are judged in the background; the reply says so.
  * revise(pid, notes) -> notes for many scenes in one go; each becomes an edit of the picture in
                        place (or a fresh drawing when the note asks for a redraw), judged against
                        the current picture, and the better one is kept. Runs in the background.
Both are the same for the studio's assistant, the editor and the MCP tools.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from pathlib import Path

from app import db

log = logging.getLogger("studio.review")

CONT_SCHEMA = {"type": "object", "properties": {"issues": {"type": "array", "items": {
    "type": "object", "properties": {"scene": {"type": "integer"}, "problem": {"type": "string"},
                                     "fix": {"type": "string"},
                                     "severity": {"type": "string", "enum": ["high", "low"]}},
    "required": ["scene", "problem", "fix", "severity"]}}}, "required": ["issues"]}

CONT_RULES = """You check a film's scene pictures AS A SEQUENCE. The first picture is a contact
sheet: every scene's first frame, numbered. After it come the characters' reference cards (each
named). Find what breaks between scenes or against the cards: a character whose build, colours,
markings, face or outfit differ from their card or from other scenes; a style that changes (one
scene realistic, the others stylised); an object or action that must carry over (the stick
gripped the same way, the same place) but does not; a scene that contradicts the story order.
For each problem give the scene number, the problem in a few words, and `fix`: ONE instruction
that would repair that scene's picture by editing it ("make Vikata rounder and shorter like his
card"). severity high = a viewer would notice. Only real problems; an empty list is fine. JSON only."""

_jobs: dict[str, asyncio.Task] = {}


def _jl(raw, default):
    try:
        return json.loads(raw) if raw else default
    except (TypeError, ValueError):
        return default


def scenes(pid: str) -> list[dict]:
    """[{n, shot, image_id, path}] in film order (n = the scene number the MCP tools use)."""
    from app import service
    out = []
    for n, s in enumerate(service.shots_of(pid), 1):
        a = db.one("SELECT path, orig_name FROM assets WHERE id=?", (s["asset_id"],)) if s["asset_id"] else None
        image_id = (a["orig_name"] or "").rsplit(".", 1)[0] if a else None
        out.append({"n": n, "shot": s, "image_id": image_id if (image_id or "").startswith("img_") else None,
                    "path": a["path"] if a and a["path"] and Path(a["path"]).exists() else None})
    return out


def contact_sheet(pid: str, width: int = 1536) -> bytes | None:
    """Every scene's picture in one numbered grid (one picture costs an agent ~1.5k tokens; ten
    separate previews cost ~20k)."""
    from PIL import Image, ImageDraw, ImageFont
    rows = [r for r in scenes(pid) if r["path"]]
    if not rows:
        return None
    cols = 4 if len(rows) > 6 else 3 if len(rows) > 2 else len(rows)
    cw = width // cols
    tiles = []
    for r in rows:
        with Image.open(r["path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((cw - 8, cw))
            tiles.append((r["n"], im.copy()))
    ch = max(t.height for _, t in tiles) + 26
    sheet = Image.new("RGB", (cw * cols, ch * ((len(tiles) + cols - 1) // cols)), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for i, (n, t) in enumerate(tiles):
        x, y = (i % cols) * cw + 4, (i // cols) * ch
        sheet.paste(t, (x, y + 24))
        d.text((x + 2, y + 2), f"Scene {n}", fill=(240, 200, 90), font=font)
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def _sheet_key(pid: str) -> str:
    return ",".join(f"{r['n']}:{r['image_id']}" for r in scenes(pid))


async def _continuity(pid: str, turn) -> list[dict]:
    from app import agent, shotpics
    sheet = contact_sheet(pid, 1280)
    if not sheet:
        return []
    project = db.one("SELECT user_id FROM projects WHERE id=?", (pid,))
    user = agent.load_user(project["user_id"])
    cards, names = [], []
    for r in db.query("SELECT * FROM prod_refs WHERE project_id=? AND kind='character' ORDER BY idx", (pid,))[:6]:
        c = shotpics.cast_card(user, r)
        if c:
            from PIL import Image
            with Image.open(io.BytesIO(c[1])) as im:
                im = im.convert("RGB")
                im.thumbnail((640, 640))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=80)
            cards.append(base64.b64encode(buf.getvalue()).decode())
            names.append(r["name"])
    style = shotpics.production_style(pid)
    story = (db.one("SELECT story FROM projects WHERE id=?", (pid,))["story"] or "")[:1200]
    out = await shotpics._ask([{"role": "system", "content": CONT_RULES}, {"role": "user", "images":
        [base64.b64encode(sheet).decode()] + cards, "content":
        f"Story: {story}\n" + (f"FILM STYLE: {style}\n" if style else "") +
        "Cards after the sheet: " + ", ".join(f"picture {i + 2} = {n}" for i, n in enumerate(names))}],
        CONT_SCHEMA, num_predict=1200)
    return [i for i in (out.get("issues") or []) if isinstance(i, dict)][:12]


async def _review_job(pid: str, autofix: bool = False) -> None:
    """Judge every scene picture that has no verdict yet, then check the sequence. autofix: the
    studio acts on its own review once per set of pictures -- scenes that fail a MUST check get
    the judge's fix, and high-severity continuity problems get theirs (2026-12-05: "for some
    reason our local llm was never used to verify or do a proper job itself")."""
    from app import agent, shotpics
    turn = agent.GpuTurn(None, urgent=False)
    try:
        await turn.acquire()
        for r in scenes(pid):
            if not r["image_id"]:
                continue
            if r["image_id"] in (_jl(r["shot"]["opts"], {}).get("_review") or {}):
                continue
            await shotpics.judge(pid, r["shot"], [r["image_id"]], turn)
            await turn.renew()
        issues = await _continuity(pid, turn)
        p = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,)))
        p["_continuity"] = {"key": _sheet_key(pid), "issues": issues, "at": db.now()}
        db.set_params(pid, p)
        log.info("%s: reviewed; continuity issues %d", pid, len(issues))
        if autofix and p.get("_autofixed") != _sheet_key(pid):
            notes = {}
            for r in scenes(pid):
                v = (_jl(r["shot"]["opts"], {}).get("_review") or {}).get(r["image_id"] or "") or {}
                if v and v.get("score", 10) < shotpics.PASS_SCORE and v.get("fix"):
                    notes[r["n"]] = v["fix"]
            for i in issues:
                if i.get("severity") == "high" and i.get("fix") and int(i.get("scene") or 0):
                    n = int(i["scene"])
                    notes[n] = (notes[n] + "; " if n in notes else "") + i["fix"]
            p["_autofixed"] = _sheet_key(pid)
            db.set_params(pid, p)
            if notes:
                log.info("%s: fixing %d scene(s) from its own review: %s", pid, len(notes), notes)
                await turn.release()
                project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
                user = agent.load_user(project["user_id"])
                rows = {r["n"]: r for r in scenes(pid)}
                await _revise_job(project, user, [(rows[n], f, False) for n, f in notes.items() if n in rows])
                return
    except Exception as exc:                                   # noqa: BLE001
        log.warning("review of %s failed: %s", pid, exc)
    finally:
        await turn.release()


def start_review(pid: str, autofix: bool = False) -> bool:
    t = _jobs.get(f"review:{pid}")
    if t is not None and not t.done():
        return False
    _jobs[f"review:{pid}"] = asyncio.create_task(_review_job(pid, autofix))
    return True


def after_pictures(pid: str) -> None:
    """Called when a production's automatic pictures are all drawn: the studio reviews the
    sequence and fixes what it finds, once per set of pictures."""
    rows = scenes(pid)
    if rows and all(r["path"] for r in rows):
        p = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,)))
        if p.get("_autofixed") != _sheet_key(pid):
            start_review(pid, autofix=True)


def review(pid: str) -> dict:
    """The studio's verdicts now (compact), starting a background review for what is missing."""
    from app import shotpics
    out, missing = [], 0
    for r in scenes(pid):
        v = (_jl(r["shot"]["opts"], {}).get("_review") or {}).get(r["image_id"] or "")
        entry = {"scene": r["n"], "title": r["shot"]["title"]}
        if not r["path"]:
            entry["state"] = "no picture yet"
        elif v is None:
            entry["state"] = "being judged"
            missing += 1
        else:
            entry.update(score=v["score"], ok=v["score"] >= shotpics.PASS_SCORE,
                         problems=v["fails"][:3], **({"suggested_fix": v["fix"]} if v.get("fix") else {}))
        rv = _jl(r["shot"]["opts"], {}).get("_revise")
        if rv:
            entry["last_revision"] = rv
        out.append(entry)
    p = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,)))
    cont = p.get("_continuity") or {}
    fresh = cont.get("key") == _sheet_key(pid)
    from app import crew as _crew
    _cs = _crew.status(pid)
    if _cs.get("stage") not in (None, "not started"):
        return {"scenes": out, "crew": _cs, "review_pending": bool(_cs.get("running"))}
    running = start_review(pid) if (missing or not fresh) else False
    return {"scenes": out, "continuity": cont.get("issues", []) if fresh else [],
            "review_pending": bool(missing or not fresh),
            **({"note": "the studio is judging the pictures without a verdict and checking the "
                        "sequence (~10-20 s a scene); call review_scenes again in a few minutes"}
               if (missing or not fresh) else {}),
            "started_now": running}


async def _revise_one(project, user, r: dict, note: str, redraw: bool) -> None:
    from app import editor, images, shotpics
    shot = db.one("SELECT * FROM shots WHERE id=?", (r["shot"]["id"],))
    opts = _jl(shot["opts"], {})
    opts["_revise"] = {"note": note[:300], "state": "working", "at": db.now()}
    db.run("UPDATE shots SET opts=? WHERE id=?", (json.dumps(opts), shot["id"]))
    try:
        if redraw or not r["path"]:
            ids = await editor.picture_options(project, user, shot["id"], note, 1, check=False)
        else:
            ids = await editor.edit_picture(user, Path(r["path"]), note, 1, shotpics.IDENTITY_MODEL)
        for i in ids:
            await images.wait(i, 600)
        cand = [i for i in ids + ([r["image_id"]] if r["image_id"] else [])
                if (db.one("SELECT status FROM images WHERE id=?", (i,)) or {"status": ""})["status"] == "succeeded"]
        res = await shotpics.judge(project["id"], shot, cand) if cand else None
        best = res["best"] if res else (ids[0] if ids else None)
        kept = bool(best and best != r["image_id"])
        if kept:
            editor.set_picture(project, user, shot["id"], best)
        state = {"note": note[:300], "state": "applied" if kept else "kept the previous picture",
                 "score": (res or {}).get("scores", {}).get(best), "at": db.now()}
    except Exception as exc:                                   # noqa: BLE001
        log.warning("revising %s: %s", shot["id"], exc)
        state = {"note": note[:300], "state": f"failed: {str(exc)[:160]}", "at": db.now()}
    shot = db.one("SELECT * FROM shots WHERE id=?", (shot["id"],))
    opts = _jl(shot["opts"], {})
    opts["_revise"] = state
    db.run("UPDATE shots SET opts=? WHERE id=?", (json.dumps(opts), shot["id"]))


async def _revise_job(project, user, items: list[tuple[dict, str, bool]]) -> None:
    for r, note, redraw in items:          # one at a time: the GPU does one picture at a time
        await _revise_one(project, user, r, note, redraw)


def revise(project, user, notes: list[dict]) -> dict:
    """notes: [{scene, note, redraw?}] -> applied in the background, judged, better kept.
    With the crew on (editor productions), each note goes to the crew's Shot Planner, which
    rewrites that scene's spec; the scene is drawn, critiqued and fixed like any other."""
    from app.config import cfg
    if cfg.CREW_PICTURES and db.params_of(project).get("editor"):
        from app import crew
        from fastapi import HTTPException
        by = {}
        for x in notes:
            try:
                by[int(x.get("scene"))] = " ".join(str(x.get("note") or "").split())[:600]
            except (TypeError, ValueError):
                raise HTTPException(400, f"{x!r}: scene must be a number")
        n_shots = len(scenes(project["id"]))
        bad = [n for n in by if not 1 <= n <= n_shots or not by[n]]
        if bad:
            raise HTTPException(400, f"no such scene or an empty note: {bad}")
        # Scenes the crew draws go to it; the others (a podcast's cut close-ups and shared two-shots,
        # charts, footage, remakes) are revised the usual way below (2026-12-06, every format).
        from app import editor, service
        shots = service.shots_of(project["id"])
        eshots = editor.ordered_shots(project["id"])
        mine = {n: v for n, v in by.items() if n <= len(shots) and editor.crew_draws(project["id"], shots[n - 1], eshots)}
        if mine:
            queued = not crew.start(project["id"], user.id, sorted(mine), mine)
            out = {"started": len(mine), "scenes": sorted(mine),
                   "note": ("queued: the crew is busy and takes these right after. " if queued else "")
                           + "the crew's shot planner rewrites each scene's spec from your note; the scene "
                           "is redrawn, critiqued and fixed (max 2 rounds). Call review_scenes afterwards."}
            rest = [x for x in notes if int(x.get("scene")) not in mine]
            if not rest:
                return out
            more = _revise_plain(project, user, rest)
            return {"started": out["started"] + more["started"], "scenes": sorted(out["scenes"] + more["scenes"]),
                    "note": out["note"] + " Other scenes: " + more["note"]}
    return _revise_plain(project, user, notes)


def _revise_plain(project, user, notes: list[dict]) -> dict:
    rows = {r["n"]: r for r in scenes(project["id"])}
    items, bad = [], []
    for x in notes:
        try:
            n = int(x.get("scene"))
        except (TypeError, ValueError):
            bad.append(f"{x!r}: scene must be a number")
            continue
        note = " ".join(str(x.get("note") or "").split())
        if n not in rows or not note:
            bad.append(f"scene {x.get('scene')}: " + ("no such scene" if n not in rows else "empty note"))
            continue
        items.append((rows[n], note, bool(x.get("redraw"))))
    if bad:
        from fastapi import HTTPException
        raise HTTPException(400, "nothing started: " + "; ".join(bad[:10]))
    key = f"revise:{project['id']}"
    t = _jobs.get(key)
    if t is not None and not t.done():
        from fastapi import HTTPException
        raise HTTPException(409, "a revision of this production is still running; check review_scenes")
    _jobs[key] = asyncio.create_task(_revise_job(project, user, items))
    return {"started": len(items), "scenes": [r["n"] for r, _n, _d in items],
            "note": f"applying {len(items)} note(s) one by one (~30-60 s each): each is edited "
                    "(or redrawn), judged against the current picture, and the better one kept. "
                    "Call review_scenes afterwards to see the result."}
