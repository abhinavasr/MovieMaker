"""The director of photography: a 27B sub-agent that owns each production's camera plan
(2026-11-29).

Why it exists: the person asked three times for Mahira's podcast close-ups to face the camera,
and three times nothing changed. Her close-ups were cut out of the two-shot, where she sat
three-quarter turned towards her co-host, so a crop could never be frontal. The assistant did not
know how shots are made, so it rewrote prompts that are never read, promised a fix, and redrew
all 19 shots, her co-host included, after "only change the girl one". The person: "you need to
educate the agent how to be a cinematographer/director; ideally this should be a sub agent
choosing shots".

What it does:
* before a production's first pictures (ensure): one pass over every shot -- framing, camera
  height and angle, eyeline, movement -- and, for fixed-camera productions (podcasts), whether
  each host's close-up is CUT from the two-shot or DRAWN on its own;
* when the person complains about how shots look (direct): it LOOKS at the current pictures,
  reads the complaint, changes only what the complaint is about and redraws only that.
Its camera note for a shot goes into the picture planner's brief (shotpics), so the still is
drawn the way the director framed it. The plan and a one-line reason per shot are stored on the
shot (opts.dp) for the person to see and override.

It ALWAYS runs on the 27B (the person, 2026-11-29: "the subagents should always be 27b not
flash next even if the default model is flash next"): calls go through agent._ollama with
cfg.PLANNER_MODEL, which never routes to Flash-Next.
"""
from __future__ import annotations

import base64
import json
import logging
from pathlib import Path

from app import db
from app.config import cfg

log = logging.getLogger("studio.director")

FRAMINGS = ("EWS", "WS", "MS", "MCU", "CU", "ECU", "OTS", "POV", "2S", "INSERT")

RULES = """You are the director of photography of a short film or a filmed podcast made by an AI
studio. You decide HOW each shot is filmed: framing, camera height and angle, where the people
look, how the body sits to camera, light, camera movement. You do not change the story, the
lines, who is in a shot or how long it is.

FILM GRAMMAR (use it, do not lecture about it):
- 180-degree rule: once the two-shot puts A on the left and B on the right, A looks screen-RIGHT
  and B looks screen-LEFT in every single, so their eyelines meet across the cut.
- Singles of a conversation: eye-level, the camera beside the other person's eyeline so the
  speaker looks JUST OFF the lens towards them; body angled no more than ~20 degrees from the
  lens. A face in profile or three-quarter away reads as "not talking to us" and lip-sync
  models animate a frontal face far better. Direct address (straight into the lens) only when
  the person asks for it or the speaker talks to the audience.
- Match singles: both hosts' close-ups the same size, height, angle and eyeline style,
  mirrored. When one host's close-up is already DRAWN (its prompt is in the brief), match it.
- Wide/two-shot to establish, singles for long speeches, back to the two-shot for quick
  exchanges; vary framing so cuts are visible (do not cut MCU to MCU of the same person).
- Low angle = power, high angle = small/vulnerable, eye-level = neutral. Keep it eye-level
  unless the moment calls for it.
- Movement is for meaning: a slow push-in for emphasis, static for talk.

HOW THIS STUDIO MAKES A SHOT (this decides what you can change):
- A shot's picture is its FIRST FRAME, drawn by an image model; a video model animates it.
- Talking shots (longtalk, talk2) animate a still face to the voice. HARD LIMIT: the face is
  frontal or near-frontal (turned at most ~20 degrees from the lens), both eyes visible, mouth
  unobstructed (microphones low and to the side). Never three-quarter, profile or
  over-the-shoulder for a talking shot: the lip-sync breaks. "Better angle" for a talking
  single means camera height, eyeline just off the lens, framing, light and background -- not
  turning the face away.
- FIXED CAMERAS (podcasts; a shot whose camera is "2S" or a host's id): every shot on one
  camera shows the SAME frame. The two-shot ("2S") is drawn once. A host's close-up is either
  CUT out of the two-shot (default: the face cannot drift, but the host keeps exactly the pose
  and angle they have in the two-shot, and the close-up's prompt is never read) or DRAWN once
  from its own prompt (any pose or angle you write, still the same person from their reference).
  Choose DRAWN when the two-shot's pose would make a bad single (side-on, turned away, covered
  by a microphone, too small to crop), or when the person asks for an angle a crop cannot give.
  Redrawing the two-shot changes every CUT close-up too, so never redraw it to fix one host.
- Shots that are not on a fixed camera are drawn one by one from their own plan.

LOOK FIRST. When you are shown pictures, `seen` comes first: for each picture, in order, what is
actually visible -- framing, how the person's head and body sit to the camera (frontal, slightly
turned, three-quarter, profile), where they look, anything covering the face. Describe only what
you see, never what the complaint or these rules lead you to expect. Then decide from what you
saw: if a picture already does what the person asks, say so and leave it; change what is really
wrong. (2026-11-29: asked to improve a frontal close-up, the director called it side-on without
looking and planned a redraw it did not need.)

YOUR ANSWER (JSON):
- seen: one entry per picture shown (empty when none were shown).
- overview: two or three sentences on the visual approach, for the person.
- cameras: only for fixed-camera productions, one entry per camera you have a decision on:
  camera ("2S" or the host's id), source ("cut" or "drawn"; "2S" is always "drawn"),
  prompt (REQUIRED for a DRAWN camera -- without it the old prompt is drawn again: the
  picture as a cinematographer describes it, 50-110 words --
  framing, camera height and angle, the host's eyeline and how they sit to camera, their look
  from the cast list, light, what is behind them; for "2S": how the two sit to camera),
  redraw (true only when the current picture must change), reason (one sentence).
- shots: one entry per shot you were asked about: shot_id, framing (one of EWS WS MS MCU CU
  ECU OTS POV 2S INSERT), camera (ONE sentence: height, angle, eyeline, body to camera,
  movement), reason (one sentence a person understands).
When the person complained, change ONLY what the complaint is about, say in the reason how the
change answers it, and never repeat a fix that already failed (you are shown what was tried)."""

SCHEMA = {
    "type": "object", "required": ["seen", "overview", "cameras", "shots"],
    "properties": {
        "seen": {"type": "array", "items": {
            "type": "object", "required": ["picture", "visible"],
            "properties": {"picture": {"type": "string"}, "visible": {"type": "string"}}}},
        "overview": {"type": "string"},
        "cameras": {"type": "array", "items": {
            "type": "object", "required": ["camera", "source", "prompt", "redraw", "reason"],
            "properties": {"camera": {"type": "string"},
                           "source": {"type": "string", "enum": ["cut", "drawn"]},
                           "prompt": {"type": "string"},
                           "redraw": {"type": "boolean"},
                           "reason": {"type": "string"}}}},
        "shots": {"type": "array", "items": {
            "type": "object", "required": ["shot_id", "framing", "camera", "reason"],
            "properties": {"shot_id": {"type": "string"},
                           "framing": {"type": "string", "enum": list(FRAMINGS)},
                           "camera": {"type": "string"},
                           "reason": {"type": "string"}}}}}}


def _jl(text, default):
    try:
        return json.loads(text) if text else default
    except (TypeError, ValueError):
        return default


def _cam(shot) -> str | None:
    return _jl(shot["opts"], {}).get("camera")


def _locked_scenes(pid: str) -> set:
    return {r["id"] for r in db.query("SELECT id FROM prod_scenes WHERE project_id=? AND locked=1",
                                      (pid,))}


def _brief(pid: str, note: str, scope: set | None) -> str:
    from app import editor
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    params = db.params_of(project)
    shots = editor.ordered_shots(pid)
    scenes = {s["id"]: s for s in db.query("SELECT * FROM prod_scenes WHERE project_id=?", (pid,))}
    # Every reference: characters, places, and the props/styles that go with them (outfits,
    # objects, the film's look), so camera notes and drawn prompts keep the established looks.
    cast = db.query("SELECT id, name, kind, description, links FROM prod_refs WHERE project_id=? "
                    "ORDER BY idx", (pid,))
    drawn = editor.drawn_closeups(pid)
    names = {r["id"]: r["name"] for r in cast}
    lines = [f"Story: {(project['story'] or '').strip()[:1500]}",
             f"Picture shape: {params.get('aspect', '9:16')}.", "Cast:"]
    for r in cast:
        goes = [names[x] for x in _jl(r["links"], []) if x in names]
        lines.append(f"- {r['name']} ({r['kind']}, id {r['id']}): {(r['description'] or '')[:400]}"
                     + (f" | goes with: {', '.join(goes)}" if goes else ""))
    cams = sorted({c for s in shots if (c := _cam(s))})
    if cams:
        lines.append("Fixed cameras (a filmed podcast):")
        for c in cams:
            if c == "2S":
                left = next((_jl(s["opts"], {}).get("left") for s in shots
                             if _cam(s) == "2S" and _jl(s["opts"], {}).get("left")), None)
                lines.append(f"- 2S: the two-shot, drawn once"
                             + (f"; {names.get(left, '?')} sits on the LEFT" if left else ""))
            else:
                first = next((s for s in shots if _cam(s) == c), None)
                lines.append(f"- {c}: {names.get(c, '?')}'s close-up, currently "
                             + (f"DRAWN from this prompt: {(first['prompt'] or '')[:500]}"
                                if c in drawn and first else
                                "CUT out of the two-shot (its prompt is not read)"))
    lines.append("Shots in film order:")
    cur_scene = None
    for i, s in enumerate(shots, 1):
        if s["scene_id"] != cur_scene:
            cur_scene = s["scene_id"]
            sc = scenes.get(cur_scene)
            if sc:
                lines.append(f"Scene \"{sc['title']}\": {(sc['summary'] or '')[:300]}"
                             + (" [LOCKED: do not change]" if sc["locked"] else ""))
        o = _jl(s["opts"], {})
        mark = "" if scope is None or s["id"] in scope else " (context only)"
        if not editor.needs_picture(pid, s):
            mark += " (no camera: made without a picture, e.g. a chart drawn by code -- leave it)"
        dp = o.get("dp") or {}
        lines.append(f"{i}. id {s['id']}{mark} [{s['framing'] or '?'} {s['make']} {s['seconds']}s"
                     + (f" camera {o['camera']}" if o.get("camera") else "") + f"] {s['title']}: "
                     + (s["prompt"] or "")[:260]
                     + (f" || your earlier note: {dp.get('camera')}" if dp.get("camera") else ""))
    tried = params.get("_dp_tried") or []
    if tried:
        lines.append("The person's earlier camera requests (standing preferences: honour them unless "
                     "the new request overrides one; if the same complaint comes back, what was done "
                     "did not work -- do something different):")
        lines += [f"- \"{t.get('note', '')[:200]}\" -> done: {t.get('did', '')[:300]}" for t in tried[-6:]]
    if note:
        lines.append(f"THE PERSON SAYS: {note}")
    if scope is not None:
        lines.append("Answer `shots` only for the shots not marked (context only).")
    return "\n".join(lines)


def _pictures(pid: str, scope: set | None, limit: int = 4) -> list[tuple[str, str]]:
    """The current pictures of the shots in scope (one per distinct picture), for the director
    to look at: [(label, base64 jpeg)]."""
    from app import editor
    out, seen = [], set()
    for s in editor.ordered_shots(pid):
        if scope is not None and s["id"] not in scope or not s["asset_id"] or s["asset_id"] in seen:
            continue
        a = db.one("SELECT path FROM assets WHERE id=?", (s["asset_id"],))
        if not a or not a["path"] or not Path(a["path"]).exists():
            continue
        seen.add(s["asset_id"])
        try:
            from io import BytesIO
            from PIL import Image
            im = Image.open(a["path"]).convert("RGB")
            im.thumbnail((768, 768))
            buf = BytesIO()
            im.save(buf, "JPEG", quality=85)
            out.append((f"current picture of \"{s['title']}\" (id {s['id']}"
                        + (f", camera {_cam(s)}" if _cam(s) else "") + ")",
                        base64.b64encode(buf.getvalue()).decode()))
        except Exception as exc:                               # noqa: BLE001
            log.warning("director could not read %s: %s", a["path"], exc)
        if len(out) >= limit:
            break
    return out


async def plan(pid: str, note: str = "", scope: set | None = None, look: bool = False,
               turn=None) -> dict:
    """Ask the 27B for a camera plan. `scope` = the shot ids to answer for (None = all)."""
    from app import agent
    pics = _pictures(pid, scope) if look else []
    content = _brief(pid, note, scope)
    if pics:
        content += "\nYou are shown, in order: " + "; ".join(lbl for lbl, _ in pics) + "."
    msg = {"role": "user", "content": content}
    if pics:
        msg["images"] = [b for _, b in pics]
    own = turn is None
    turn = turn or agent.GpuTurn(None)
    try:
        if own:
            await turn.acquire()
        res = await agent._ollama("/api/chat", {
            "model": cfg.PLANNER_MODEL, "stream": False, "think": False, "format": SCHEMA,
            "messages": [{"role": "system", "content": RULES}, msg],
            "options": {"num_ctx": 32768, "temperature": 0.3, "num_predict": 6000}},
            timeout=900)
    finally:
        if own:
            await turn.release()
    out = agent._parse_json((res.get("message") or {}).get("content", "")) or {}
    log.info("%s: camera plan by %s: %d camera(s), %d shot(s)%s", pid, cfg.PLANNER_MODEL,
             len(out.get("cameras") or []), len(out.get("shots") or []),
             " (looked at %d picture(s))" % len(pics) if pics else "")
    return out


def _apply_shots(pid: str, out: dict, scope: set | None) -> list[str]:
    """Write the director's framing and camera notes onto the shots. Returns the ids of shots
    whose look changed (framing or camera note)."""
    from app import editor
    locked = _locked_scenes(pid)
    changed = []
    for e in out.get("shots") or []:
        sid = str(e.get("shot_id") or "")
        s = db.one("SELECT * FROM shots WHERE id=? AND project_id=?", (sid, pid))
        if s is None or scope is not None and sid not in scope or s["scene_id"] in locked \
                or not editor.needs_picture(pid, s):
            continue
        o = _jl(s["opts"], {})
        note = str(e.get("camera") or "").strip()[:400]
        framing = e.get("framing") if e.get("framing") in FRAMINGS else s["framing"]
        if o.get("camera"):
            framing = s["framing"]          # a fixed camera's framing is the camera's
        was = ((o.get("dp") or {}).get("camera"), s["framing"])
        o["dp"] = {"camera": note, "reason": str(e.get("reason") or "").strip()[:300],
                   "at": db.now()}
        db.run("UPDATE shots SET opts=?, framing=? WHERE id=?", (json.dumps(o), framing or "", sid))
        if was != (note, framing):
            changed.append(sid)
    editor._touch(pid)
    return changed


def _camera_entries(pid: str, out: dict) -> list[dict]:
    """The camera decisions that name a real camera. A DRAWN close-up with no usable prompt
    gets one made from the director's own note for that camera's shots plus the character's
    description -- otherwise the old prompt would be drawn again."""
    from app import editor
    shots = editor.ordered_shots(pid)
    cams = {c for s in shots if (c := _cam(s))}
    notes = {str(e.get("shot_id")): str(e.get("camera") or "") for e in out.get("shots") or []}
    keep = []
    for c in out.get("cameras") or []:
        if c.get("camera") not in cams:
            continue
        if c["camera"] != "2S" and c.get("source") == "drawn" and len(str(c.get("prompt") or "")) < 40:
            ref = db.one("SELECT name, description FROM prod_refs WHERE id=?", (c["camera"],))
            note = next((notes[s["id"]] for s in shots if _cam(s) == c["camera"] and notes.get(s["id"])), "")
            if ref:
                c = {**c, "prompt": f"Medium close-up of {ref['name']}. {note} "
                                    f"{(ref['description'] or '')[:600]}".strip()}
        keep.append(c)
    return keep


async def ensure(pid: str, user, since: float | None = None) -> bool:
    """The first camera plan of a production, before its first pictures. Changes only shots
    and cameras that have no picture yet; never queues drawing (the caller is the drawing
    loop). Returns True when a plan was made."""
    from app import editor
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    params = db.params_of(project)
    if params.get("_dp_done"):
        return False
    shots = editor.ordered_shots(pid)
    if not shots:
        return False
    try:
        out = await plan(pid)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("%s: no camera plan: %s", pid, exc)
        return False
    if since is not None and editor.stopped_since(pid, since):
        return False
    bare = {s["id"] for s in shots if not s["asset_id"]}
    _apply_shots(pid, out, bare)
    for c in _camera_entries(pid, out):
        cam = c["camera"]
        if cam == "2S" or any(s["asset_id"] for s in shots if _cam(s) == cam):
            continue                        # already drawn: only a complaint changes it
        editor.set_closeup(pid, user, cam, c.get("source") == "drawn",
                           str(c.get("prompt") or ""), queue=False)
    p2 = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,)))
    p2["_dp_done"] = db.now()
    p2["_dp_overview"] = str(out.get("overview") or "")[:600]
    db.set_params(pid, p2)
    return True


async def direct(pid: str, user, note: str, shot_ids: list[str] | None = None) -> dict:
    """A complaint about how shots look: re-plan the cameras of these shots (all when none are
    named), looking at their current pictures, and redraw only what the plan changes."""
    from app import editor
    shots = editor.ordered_shots(pid)
    scope = {s for s in (shot_ids or []) if any(x["id"] == s for x in shots)} or \
        {s["id"] for s in shots}
    # A complaint about one fixed camera covers every shot on it.
    cams_in = {_cam(s) for s in shots if s["id"] in scope} - {None}
    scope |= {s["id"] for s in shots if _cam(s) in cams_in}
    out = await plan(pid, note, scope, look=True)
    if not out.get("shots") and not out.get("cameras"):
        return {"error": "the director did not answer; try again"}
    changed = _apply_shots(pid, out, scope)
    did = []
    for c in _camera_entries(pid, out):
        cam = c["camera"]
        if cam != "2S" and cam in cams_in:
            want = c.get("source") == "drawn"
            if want != (cam in editor.drawn_closeups(pid)) or (want and c.get("redraw")):
                r = editor.set_closeup(pid, user, cam, want, str(c.get("prompt") or ""), queue=True)
                did.append(f"{r.get('character')}'s close-up {'drawn' if want else 'cut from the two-shot'}"
                           + (f": {str(c.get('prompt'))[:160]}" if want and c.get("prompt") else ""))
            changed = [s for s in changed if _cam(db.one("SELECT opts FROM shots WHERE id=?", (s,))) != cam]
        elif cam == "2S" and "2S" in cams_in and c.get("redraw"):
            first = next((s for s in shots if _cam(s) == "2S"), None)
            if first:
                o = _jl(db.one("SELECT opts FROM shots WHERE id=?", (first["id"],))["opts"], {})
                if c.get("prompt"):
                    o["dp"] = {**(o.get("dp") or {}), "camera": str(c["prompt"])[:400],
                               "reason": str(c.get("reason") or "")[:300], "at": db.now()}
                    db.run("UPDATE shots SET opts=? WHERE id=?", (json.dumps(o), first["id"]))
                await editor._t_draw(user, {"project_id": pid, "shot_ids": [first["id"]],
                                            "redraw": True}, "")
                did.append("two-shot redrawn (and the close-ups cut from it)")
            changed = [s for s in changed if _cam(db.one("SELECT opts FROM shots WHERE id=?", (s,))) is None]
    # Shots on no fixed camera whose framing or camera note changed get a new picture.
    # Only shots whose video is made FROM their picture: a chart (make "graphic") is drawn by
    # code from its numbers -- 2026-11-29 the director "reframed" 4 charts and they got
    # AI-drawn fake charts as pictures (the video was unaffected, the GPU time was not).
    loose = [s for s in changed
             if (row := db.one("SELECT * FROM shots WHERE id=?", (s,))) is not None
             and _cam(row) is None and editor.needs_picture(pid, row)]
    if loose:
        await editor._t_draw(user, {"project_id": pid, "shot_ids": loose, "redraw": True}, "")
        did.append(f"{len(loose)} shot(s) redrawn with new framing")
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    params = db.params_of(project)
    params["_dp_tried"] = (params.get("_dp_tried") or [])[-7:] + [
        {"note": note[:300], "did": "; ".join(did) or "camera notes only", "at": db.now()}]
    db.set_params(pid, params)
    return {"project_id": pid, "seen": out.get("seen") or [], "overview": out.get("overview", ""),
            "changed": did or ["no picture had to change"],
            "shots": [{"shot_id": e.get("shot_id"), "framing": e.get("framing"),
                       "camera": e.get("camera"), "reason": e.get("reason")}
                      for e in out.get("shots") or [] if e.get("shot_id") in scope][:30],
            "cameras": [{"camera": c.get("camera"), "source": c.get("source"),
                         "reason": c.get("reason")} for c in _camera_entries(pid, out)]}
