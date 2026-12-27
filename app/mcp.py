"""The MCP endpoint -- Story Studio as a set of tools an assistant can call.

Streamable HTTP, stateless: every POST to /mcp is one JSON-RPC message and gets
one JSON answer. There is no session and no server-sent stream, because nothing
here pushes -- a render takes minutes, so the assistant starts it and polls
`get_status`, the same way the project page does.

The tools are a second front door onto `app.service`, not a second
implementation. Each handler finds the project, calls the same function the
form handler calls, and reports what the project looks like afterwards.

Vocabulary: the pages say "shot", assistants are told "scene". They are the
same row. A video made WITH scenes is a `storyboard` project; one made WITHOUT
is a `single` clip.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import ipaddress
import json
import logging
import socket
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from app import agentguide, auth, band, jobskills, db, gpuqueue, images, music, oauth, render, service, sing, speech, voices
from app.instruments import INSTRUMENTS, MAX_PICKED
from app.config import cfg

log = logging.getLogger("studio.mcp")
router = APIRouter()

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
VIDEO_LINK_TTL = 24 * 3600
UPLOAD_LINK_TTL = 3600

# The instructions every client gets at initialize: short, hard rules first (2026-12-05: the
# old 7,616-character text was cut at ~4,195 by claude.ai, losing "never copy a production" and
# the use cases). The full guide lives in app/agentguide.py and is served by get_guide, as
# /skills/story-studio/SKILL.md and as /llms.txt.
INSTRUCTIONS = agentguide.SHORT


# --------------------------------------------------------------------------- views

def _project(user: auth.User, args: dict):
    return service.owned_project(user, str(args.get("project_id") or ""))


def _video_url(project, base: str) -> str | None:
    path = project["output_path"]
    if project["status"] != "succeeded" or not path or not Path(path).exists():
        return None
    return base + service.signed_path("video", project["id"], VIDEO_LINK_TTL)


USE_CASES = {
    "animate": "Bring the picture to life: camera moves and gentle action from the scene's picture (MiniMax H3 image-to-video). Silent. The default.",
    "perform": "Keep characters true to references: the scene picture plus reference videos guide it (MiniMax H3 reference-to-video).",
    "longtalk": "Talk or sing for longer (up to 60 s): the person in the picture says or sings the scene's voice (InfiniteTalk). Needs set_scene_voice.",
    "talk2": "Two people talk: two people in the picture, speaker 1 then speaker 2, each with their own voice (InfiniteTalk). Needs set_scene_voice for both; opts.layout left_right (default) or right_left says who is speaker 1.",
    "motion": "Copy a dance or movement: the person in the picture makes exactly the movements of a video (Wan Animate 2). Needs set_scene_video. Silent.",
    "recast": "Recast a video: the person in the scene's picture replaces someone in a video, keeping its motion, camera, place and sound (Viggle Remake). The scene picture should be a frame of that video redrawn with the new person. Needs set_scene_video; opts.who names who is replaced. 4-14 s.",
    "restyle": "Change a video's look: outfits, weather, setting, style (Viggle Remake edit). The scene picture should be a frame of the video with the change. Needs set_scene_video; opts.change says what changes. 4-14 s.",
}

def _scenes(project_id: str, images: list) -> list[dict]:
    from app import editor
    number = {a["id"]: i + 1 for i, a in enumerate(images)}
    out = []
    for i, s in enumerate(service.shots_of(project_id)):
        d = {"scene": i + 1, "title": s["title"], "prompt": s["prompt"],
             "seconds": s["seconds"], "picture": number.get(s["asset_id"]),
             "use_case": s["make"] or "animate", "status": s["status"],
             **({"error": s["error"]} if s["error"] else {})}
        vids = editor._ref_video_items(project_id, s)
        if vids:
            d["video"] = vids[0][0]
        nm = {r["id"]: r["name"] for r in db.query("SELECT id, name FROM prod_refs WHERE project_id=?", (project_id,))}
        own = [nm[x] for x in json.loads(s["refs"] or "[]") if x in nm]
        if own:
            d["characters"] = own
        w = json.loads(s["opts"] or "{}").get("wear") or {}
        if w:
            d["wear"] = {nm.get(k, k): [nm.get(x, x) for x in v] for k, v in w.items()}
        opts = json.loads(s["opts"] or "{}")
        if opts.get("speakers"):
            d["voices"] = len([x for x in opts["speakers"] if x.get("clip")])
        for k in ("layout", "who", "change"):
            if opts.get(k):
                d[k] = opts[k]
        out.append(d)
    return out


def _describe(project_id: str, base: str) -> dict:
    project = db.one("SELECT * FROM projects WHERE id=?", (project_id,))
    assets = db.query("SELECT * FROM assets WHERE project_id=? ORDER BY kind, idx", (project_id,))
    images = [a for a in assets if a["kind"] == "image"]
    audios = [a for a in assets if a["kind"] == "audio"]
    params = db.params_of(project)
    single = project["mode"] == "single"
    max_img, max_aud = service.limits(project["mode"])
    settings = {"orientation": params.get("orientation", "portrait"),
                "size": f"{params.get('width', 480)}x{params.get('height', 864)}"}
    if single:
        settings["seconds"] = params.get("seconds", 10)
        settings["reference_fidelity"] = params.get("ref_image_size", "match")
    else:
        settings["seconds_per_new_scene"] = params.get("seconds", cfg.DEFAULT_SHOT_SECONDS)
        settings["match_cuts"] = bool(params.get("continuity"))
    settings["upscale"] = params.get("upscale", "off")
    out = {
        "project_id": project_id,
        "title": project["title"],
        **service.retention(project["updated_at"]),
        "mode": project["mode"],
        "made": ("without scenes: one clip from the story, pictures used as references, "
                 "sound generated" if single else
                 "with scenes: one picture per scene, clips joined into one film"),
        "story": project["story"],
        "settings": settings,
        "pictures": [{"picture": i + 1, "name": a["orig_name"],
                      **({"tag": f"<Picture {i + 1}>"} if single else {})}
                     for i, a in enumerate(images)],
        "picture_slots": max_img,
        "audio": [a["orig_name"] for a in audios],
        "audio_slots": max_aud,
        "status": project["status"],
        "progress": project["progress"],
        "message": project["message"],
        "page_url": f"{base}/projects/{project_id}",
    }
    if not single:
        # 2026-11-26: ChatGPT had no way to send the person to the editor and the project page
        # had no button, so "the projects are unable to move to the editor".
        out["editor_url"] = f"{base}/edit/{project_id}"
        out["in_editor"] = bool(params.get("editor"))
    if not single:
        out["scenes"] = _scenes(project_id, images)
        chars = db.query("SELECT name, kind, approved FROM prod_refs WHERE project_id=? ORDER BY idx", (project_id,))
        if chars:
            out["characters"] = [f"{c['name']} ({c['kind']}"
                                 f"{', look not chosen yet' if c['kind'] == 'character' and not c['approved'] else ''})"
                                 for c in chars]
    if project["error"]:
        out["error"] = project["error"]
    video = _video_url(project, base)
    if video:
        out["video_url"] = video
        out["video_has_sound"] = bool(project["has_audio"])
    return out


def _status(project_id: str, base: str) -> dict:
    project = db.one("SELECT * FROM projects WHERE id=?", (project_id,))
    out = {"project_id": project_id, "status": project["status"],
           "progress": project["progress"], "message": project["message"],
           "renders_waiting": render.queue_depth()}
    if project["error"]:
        out["error"] = project["error"]
    if project["mode"] == "storyboard":
        from app import editor
        # One line on whose turn it is: "studio" = wait and poll; "you" = the person (or you, the
        # agent, for them) does `what` next.
        out["whose_turn"] = editor.whose_turn(project)
        out["scenes"] = [{"scene": i + 1, "status": s["status"],
                          **({"has_picture": True} if s["asset_id"] else {}),
                          **({"error": s["error"]} if s["error"] else {})}
                         for i, s in enumerate(service.shots_of(project_id))]
        prog = editor.drawing_progress(project_id)
        if prog:
            out["pictures"] = {k: prog[k] for k in ("shots_done", "shots_total", "pictures_done",
                                                     "pictures_pending", "eta_s", "waiting_for_looks")}
            # 2026-12-12 (Batiyao): a client polls `status`; while scene pictures are being drawn
            # the project itself is a draft, which read as "finished".
            if not service.is_rendering(project):
                done, total = prog["shots_done"], max(1, prog["shots_total"])
                if prog["waiting_for_looks"] and not prog["pictures_pending"]:
                    out["message"] = ("waiting for the person to choose the looks of "
                                      f"{', '.join(prog['waiting_for_looks'])} in the editor")
                else:
                    out.update(status="running", progress=int(done * 100 / total),
                               message=f"drawing scene pictures: {done} of {total} scenes done")
                    if prog.get("eta_s"):
                        out["eta_seconds"] = int(prog["eta_s"])
    if project["status"] == "queued":
        pos = render.queue_position(project_id)
        if pos:
            out["queue_position"] = pos
    video = _video_url(project, base)
    if video and db.params_of(project).get("editor"):
        # Editor productions: the joined render has no sound; the film with its sound is the
        # export mix (get_status starts it). Until it is made, the job is still running.
        from app import editor
        mix = editor.fresh_mix(project)
        exp = db.params_of(project).get("_export") or {}
        if mix:
            out["video_has_sound"] = render._has_audio(mix)
        elif exp.get("status") == "running" or project_id in editor._exporting:
            out.update(status="running", progress=99, message="mixing the sound into the film")
            out["next"] = "the sound is being mixed in; call get_status again in 20 seconds"
            return out
        else:
            out["video_has_sound"] = bool(project["has_audio"])
            if exp.get("status") == "failed":
                out["note"] = f"the sound could not be mixed in: {exp.get('error', '')[:200]}"
        out["video_url"] = video
    elif video:
        out["video_url"] = video
        out["video_has_sound"] = bool(project["has_audio"])
    elif service.is_rendering(project):
        out["next"] = "not finished; call get_status again in 20-30 seconds"
    return out


async def _ensure_mix(project) -> None:
    """Start the CPU mix of a finished editor production when it has none newer than its render
    (and none failed since). Autopilot does this for website productions; MCP ones need it too."""
    from app import editor
    if project["status"] != "succeeded" or not db.params_of(project).get("editor") or \
            not project["output_path"] or not Path(project["output_path"]).exists():
        return
    if editor.fresh_mix(project) or project["id"] in editor._exporting:
        return
    exp = db.params_of(project).get("_export") or {}
    if exp.get("status") == "running" or (exp.get("status") == "failed" and
                                          exp.get("at", 0) >= Path(project["output_path"]).stat().st_mtime):
        return
    try:
        await editor.export(project)
    except HTTPException as exc:
        log.info("mix of %s not started: %s", project["id"], exc.detail)


# --------------------------------------------------------------------------- fetching

async def _fetch_public(url: str, limit: int) -> tuple[str, str, bytes]:
    """Download a picture or audio file an assistant gave by URL.

    This is the one place the server makes a request to an address a caller
    chose, and it sits on a docker network next to the WIS API. So every hop is
    resolved first and refused unless all of its addresses are public, and
    redirects are followed by hand so each one gets the same check. The body is
    only ever parsed as media and never echoed back, which is what limits a
    resolver that changes its answer between the check and the connect.
    """
    loop = asyncio.get_running_loop()
    # Named honestly: several image hosts refuse a library's default agent.
    agent = {"User-Agent": "StoryStudio/1.0 (media fetch for a user-supplied URL)"}
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=False,
                                 headers=agent) as client:
        for _ in range(4):
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise HTTPException(400, f"{url[:200]} is not an http(s) URL")
            try:
                infos = await loop.getaddrinfo(parts.hostname, parts.port or 443,
                                               type=socket.SOCK_STREAM)
            except OSError:
                raise HTTPException(400, f"could not resolve {parts.hostname}")
            if not infos or any(not ipaddress.ip_address(i[4][0]).is_global for i in infos):
                raise HTTPException(400, f"{parts.hostname} is not a public address")
            try:
                async with client.stream("GET", url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        url = urljoin(url, resp.headers.get("location", ""))
                        continue
                    if resp.status_code >= 400:
                        raise HTTPException(400, f"{parts.hostname} answered HTTP "
                                                 f"{resp.status_code} for that URL")
                    chunks, size = [], 0
                    async for chunk in resp.aiter_bytes():
                        size += len(chunk)
                        if size > limit:
                            raise HTTPException(
                                413, f"that file is over {cfg.MAX_UPLOAD_MB} MB")
                        chunks.append(chunk)
                    name = Path(parts.path).name or "download"
                    ctype = resp.headers.get("content-type", "").split(";")[0].strip()
                    return name, ctype, b"".join(chunks)
            except httpx.HTTPError as exc:
                raise HTTPException(400, f"could not download from {parts.hostname}: "
                                         f"{type(exc).__name__}")
    raise HTTPException(400, "too many redirects")


# --------------------------------------------------------------------------- tools

def _list_projects(user, args, base):
    rows = db.query("SELECT * FROM projects WHERE user_id=? ORDER BY updated_at DESC LIMIT 60",
                    (user.id,))
    out = []
    for p in rows:
        counts = db.one("SELECT COUNT(*) AS n FROM assets WHERE project_id=? AND kind='image'",
                        (p["id"],))
        url = _video_url(p, base) or (f"{base}/edit/{p['id']}" if db.params_of(p).get("editor")
                                      else f"{base}/projects/{p['id']}")
        out.append({"project_id": p["id"], "title": p["title"], "url": url, "mode": p["mode"],
                    "status": p["status"], "pictures": counts["n"],
                    "has_video": _video_url(p, base) is not None,
                    **({"in_editor": bool(db.params_of(p).get("editor"))} if p["mode"] == "storyboard" else {}),
                    **service.retention(p["updated_at"])})
    return {"projects": out}


def _get_project(user, args, base):
    return _describe(_project(user, args)["id"], base)


def _base_title(title: str) -> str:
    """"One Biscuit — Corrected Storyboard" -> "one biscuit": the part before a version suffix."""
    import re
    t = re.split(r"\s+[—–:|(\[]\s*|\s+-\s+", (title or "").strip().lower(), maxsplit=1)[0]
    t = re.sub(r"\b(v\d+|copy|new|revised|fixed|final|corrected)\b", " ", t)
    return " ".join(t.split())


def _similar_production(user, title: str, story: str):
    """An existing production this create_project would duplicate, or None (2026-12-05).

    Codex 'fixed' a person's production by creating "One Biscuit — Corrected Storyboard" and then
    "— Revised Opening and Spoon Shot" and deleting the original; an Ep01 batch had up to 7 projects
    per clip. Only productions in the editor (the person's real ones) from the last 60 days count."""
    import difflib
    bt, st = _base_title(title), " ".join((story or "").split())[:800].lower()
    for p in db.query("SELECT * FROM projects WHERE user_id=? AND mode='storyboard' AND created_at>? "
                      "ORDER BY updated_at DESC LIMIT 200", (user.id, db.now() - 60 * 86400)):
        if not db.params_of(p).get("editor"):
            continue
        if bt and len(bt) >= 3 and _base_title(p["title"]) == bt:
            return p
        other = " ".join((p["story"] or "").split())[:800].lower()
        if len(st) > 80 and len(other) > 80 and \
                difflib.SequenceMatcher(None, st, other).quick_ratio() > 0.9 and \
                difflib.SequenceMatcher(None, st, other).ratio() > 0.85:
            return p
    return None


def _create_project(user, args, base):
    title = str(args.get("title") or "").strip()
    if not title:
        raise HTTPException(400, "a title is required")
    if not args.get("new_version"):
        twin = _similar_production(user, title, str(args.get("story") or ""))
        if twin is not None:
            raise HTTPException(409, (
                f"not created: the person already has this production, \"{twin['title']}\" "
                f"(project_id {twin['id']}, editor_url {base}/edit/{twin['id']}). Make the fixes IN "
                "it (set_scenes, set_characters, edit_picture, render_video with scenes=[...]); a "
                "copy leaves them several half-versions. Only if the person explicitly asked for a "
                "separate new production, call create_project again with new_version=true."))
    project_id = service.create_project(user, title, str(args.get("mode") or "storyboard"),
                                        str(args.get("story") or ""))
    orientation = args.get("orientation")
    from app import editor as _ed
    if args.get("aspect") in _ed.ASPECTS:
        # The four shapes of the New production form; 2.39:1 renders 16:9, cropped on export.
        _ed.set_aspect(db.one("SELECT * FROM projects WHERE id=?", (project_id,)), args["aspect"])
    elif orientation in service.SIZES:
        service.save_settings(db.one("SELECT * FROM projects WHERE id=?", (project_id,)),
                              orientation=orientation)
    # The kind of production, as in the New production form (2026-11-27: the assistant asks
    # for the same choices in conversation); it opens as a production in Video.
    from app import formats
    fmt = str(args.get("format") or "")
    brief = ""
    if formats.get(fmt) and str(args.get("mode") or "storyboard") == "storyboard":
        answers = args.get("answers") if isinstance(args.get("answers"), dict) else {}
        p = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (project_id,)))
        p["editor"] = True
        p["format"] = fmt
        p["format_answers"] = {k: v for k, v in answers.items() if isinstance(v, (str, int, float))}
        db.set_params(project_id, p)
        brief = formats.brief(fmt, p["format_answers"])
    out = _describe(project_id, base)
    if brief:
        out["format_basics"] = brief
    out["next"] = ("add pictures with add_file (files in this chat), add_media (public URLs) "
                   "or get_upload_link (local files via curl), then write the scenes or the story and call render_video")
    return out


def _update_project(user, args, base):
    project = _project(user, args)
    orientation = args.get("orientation")
    if orientation is not None and orientation not in service.SIZES:
        raise HTTPException(400, "orientation must be portrait, landscape or square")
    fidelity = args.get("reference_fidelity")
    if fidelity is not None and fidelity not in ("match", "max"):
        raise HTTPException(400, "reference_fidelity must be match or max")
    service.save_settings(
        project,
        title=args.get("title"), story=args.get("story"), mode=args.get("mode"),
        orientation=orientation, seconds=args.get("seconds"),
        continuity=args.get("match_cuts"), ref_image_size=fidelity,
        upscale=args.get("upscale"))
    return _describe(project["id"], base)


async def _add_media(user, args, base):
    project = _project(user, args)
    urls = args.get("urls")
    if not isinstance(urls, list) or not urls or len(urls) > 12:
        raise HTTPException(400, "urls must be a list of 1-12 public http(s) links")
    limit = cfg.MAX_UPLOAD_MB * 1024 * 1024
    files = [await _fetch_public(str(u), limit) for u in urls]
    added = service.add_files(project, files)
    out = _describe(project["id"], base)
    out["added"] = added
    return out


async def _add_file(user, args, base):
    """One picture or audio file handed over by the assistant itself.

    ChatGPT keeps the images it generates (and the files a person attaches) in
    a sandbox that cannot reach this server, so an upload link is useless to
    it. What it CAN do is pass the file as a tool argument: for a field named
    in `openai/fileParams` it substitutes {download_url, file_id}, and the
    download happens from here. `base64` is the same door for clients that have
    the bytes but no such mechanism.
    """
    project = _project(user, args)
    if args.get("music_id"):
        added = music.add_to_project(user, str(args["music_id"]), project)
        out = _describe(project["id"], base)
        out["added"] = added
        return out
    if args.get("speech_id"):
        if db.params_of(project).get("editor"):
            # 2026-12-05: a Burmese episode got one preset-voice narration as a soundtrack on top
            # of its lines; the studio assistant then spent 46 steps undoing it.
            raise HTTPException(400, (
                "this production is in the editor, where speech belongs to scenes, not to a "
                "soundtrack: give a talking scene its voice with set_scene_voice (use_case longtalk "
                "or talk2), or let the person add lines in the editor's timeline (editor_url). "
                "Narration: one unseen narrator = one designed voice."))
        added = speech.add_to_project(user, str(args["speech_id"]), project)
        out = _describe(project["id"], base)
        out["added"] = added
        return out
    if args.get("image_id"):
        added = images.add_to_project(user, str(args["image_id"]), project)
        out = _describe(project["id"], base)
        out["added"] = added
        return out
    from app import editor
    # Videos are bigger than pictures; the picture/audio cap is applied after the sniff below.
    limit = max(cfg.MAX_UPLOAD_MB, editor.REF_VIDEO_UPLOAD_MB) * 1024 * 1024
    ref, raw64 = args.get("file"), args.get("base64")
    given_name = str(args.get("filename") or "")
    if isinstance(ref, dict) and ref.get("download_url"):
        name, ctype, raw = await _fetch_public(str(ref["download_url"]), limit)
        name = given_name or str(ref.get("file_name") or ref.get("name") or name)
        ctype = str(ref.get("mime_type") or ctype)
    elif isinstance(ref, str) and ref.startswith(("http://", "https://")):
        name, ctype, raw = await _fetch_public(ref, limit)
        name = given_name or name
    elif isinstance(raw64, str) and raw64:
        if raw64.startswith("data:"):
            raw64 = raw64.partition(",")[2]
        try:
            raw = base64.b64decode(raw64, validate=False)
        except ValueError:
            raise HTTPException(400, "base64 is not valid base64")
        name, ctype = given_name or ("upload.mp4" if _is_video("", "", raw) else "upload.png"), ""
    else:
        raise HTTPException(
            400, "pass `image_id` (a picture made with generate_image), `file` (an attached or "
                 "generated file) or `base64`. If your client can do none of these, use "
                 "add_media with a public URL, or get_upload_link.")
    if _is_video(name, ctype, raw):
        return _add_video(user, project, name, raw, str(args.get("change") or "").strip(), base)
    if len(raw) > cfg.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"pictures and audio files up to {cfg.MAX_UPLOAD_MB} MB")
    added = service.add_files(project, [(name, ctype, raw)])
    out = _describe(project["id"], base)
    out["added"] = added
    return out


VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".3gp")


def _is_video(name: str, ctype: str, raw: bytes) -> bool:
    if (ctype or "").lower().startswith("video/") or Path(name or "").suffix.lower() in VIDEO_EXTS:
        return True
    head = raw[:16]
    # ISO media (mp4/mov/3gp: "ftyp" at byte 4, but not the HEIF/AVIF still-picture brands),
    # or Matroska/WebM (EBML magic).
    if head[4:8] == b"ftyp" and head[8:12] not in (b"heic", b"heix", b"mif1", b"avif", b"msf1"):
        return True
    return head[:4] == b"\x1a\x45\xdf\xa3"


def _add_video(user, project, name: str, raw: bytes, change: str, base: str) -> dict:
    """2026-12-12 (Batiyao phone tests): a person's own video, sent as a file, becomes a new
    RESTYLE scene -- its look changed as `change` says, its action and sound kept. Before this
    a video could only arrive by public URL (set_scene_video), which a phone cannot give."""
    from app import editor
    if project["mode"] != "storyboard":
        raise HTTPException(400, "a video goes into a storyboard project: create_project with "
                                 "mode storyboard, then add_file the video with `change`")
    if not change:
        raise HTTPException(400, "say what to change in the video with `change`, e.g. "
                                 "\"a hand-drawn cartoon\" or \"it is snowing\"; its action and "
                                 "sound are kept")
    params = db.params_of(project)
    if not params.get("editor"):
        if service.images_of(project["id"]) or service.shots_of(project["id"]):
            raise HTTPException(400, "this project's scenes are pictures; put the video in a new "
                                     "storyboard project (create_project mode storyboard)")
        params["editor"], params["format"] = True, params.get("format") or "free"
        db.set_params(project["id"], params)
        project = db.one("SELECT * FROM projects WHERE id=?", (project["id"],))
    if not editor.scenes_of(project["id"]):
        editor.add_scene(project, title=project["title"][:80])
    part = editor.scenes_of(project["id"])[-1]["id"]
    sid = editor.add_shot(project, part, title=Path(name).stem[:80] or "Your video",
                          prompt=change[:1000], make="restyle", user=user)
    try:
        editor.add_ref_video(project, sid, upload=(name or "video.mp4", raw))
    except HTTPException:
        editor.delete_shot(project, sid)
        raise
    shot = db.one("SELECT * FROM shots WHERE id=?", (sid,))
    vid = json.loads(shot["ref_videos"] or "[]")[0]["path"]
    secs = editor._probe_media_seconds(Path(vid))
    editor.edit_shot(project, sid, opts={"change": change[:500]},
                     **({"seconds": secs} if secs > 0 else {}))
    scene = [s["id"] for s in service.shots_of(project["id"])].index(sid) + 1
    out = _describe(project["id"], base)
    out["added"] = {"scene": scene, "use_case": "restyle", "change": change[:500],
                    "video_seconds": round(secs, 1),
                    **({"note": f"only the first {cfg.REMAKE_MAX_SECONDS} s are restyled"}
                       if secs > cfg.REMAKE_MAX_SECONDS else {})}
    out["next"] = "call render_video with this project_id, then get_status every 30 s"
    return out


def _get_upload_link(user, args, base):
    project = _project(user, args)
    url = base + service.signed_path("upload", project["id"], UPLOAD_LINK_TTL)
    return {
        "upload_url": url,
        "expires_in_seconds": UPLOAD_LINK_TTL,
        "how": "POST multipart/form-data with one or more `files` fields. Pictures: PNG, JPEG "
               f"or WebP. Audio: WAV, MP3, FLAC, OGG or M4A. Up to {cfg.MAX_UPLOAD_MB} MB each. "
               "Pictures are numbered in the order they arrive.",
        "curl": f"curl -sS -F 'files=@first.png' -F 'files=@second.png' '{url}'",
        "or_in_a_browser": f"{base}/projects/{project['id']}",
    }


async def _plan_scenes(user, args, base):
    project = _project(user, args)
    how = await service.plan_shots(project)
    out = _describe(project["id"], base)
    out["planned_by"] = ("the studio's planner" if how == "planned" else
                         "an even split of the story, because the planner was busy with a "
                         "render — rewrite these with set_scenes, or call plan_scenes again "
                         "when nothing is rendering")
    return out


def _set_scenes(user, args, base):
    from app import editor
    project = _project(user, args)
    scenes = args.get("scenes")
    if not isinstance(scenes, list) or not scenes or not all(isinstance(s, dict) for s in scenes):
        raise HTTPException(400, "scenes must be a list of {scene, prompt, title?, seconds?}")
    # Validate the whole list before any write (2026-12-05: a bad use_case used to leave the
    # scenes half-written, and a scene number past the end raised IndexError -> "internal error").
    numbers = []
    for i, s in enumerate(scenes, 1):
        try:
            numbers.append(int(s.get("scene", i)))
        except (TypeError, ValueError):
            raise HTTPException(400, f"scene {i}: `scene` must be a number")
        if s.get("use_case") is not None and s["use_case"] not in USE_CASES:
            raise HTTPException(400, f"scene {numbers[-1]}: use_case must be one of {', '.join(USE_CASES)}")
        if s.get("characters") is not None and not isinstance(s["characters"], list):
            raise HTTPException(400, f"scene {numbers[-1]}: characters must be a list of names")
    in_editor = bool(db.params_of(project).get("editor"))
    have = max(len(service.shots_of(project["id"])), len(service.images_of(project["id"])))
    if len(set(numbers)) != len(numbers) or any(n < 1 for n in numbers):
        raise HTTPException(400, f"each scene number must be 1 or more and appear once; got {numbers}")
    if in_editor:
        # 2026-12-05, ChatGPT: "the episode guide instructs me to configure scenes before
        # generating pictures, but set_scenes rejects scenes without existing pictures." In an
        # editor production scenes come FIRST (draw_scene_pictures draws them from their prompt and
        # characters): numbers past the end create new scenes, in order, without gaps.
        new = sorted(n for n in numbers if n > have)
        if new and new != list(range(have + 1, have + len(new) + 1)):
            raise HTTPException(400, f"this production has {have} scene(s); new scenes must "
                                     f"continue from {have + 1} without gaps (got {new})")
        if new:
            if not editor.scenes_of(project["id"]):
                editor.add_scene(project, title=project["title"][:80])
            part = editor.scenes_of(project["id"])[-1]["id"]
            for n in new:
                s = next(x for x in scenes if int(x.get("scene", 0)) == n)
                editor.add_shot(project, part, title=str(s.get("title") or f"Scene {n}")[:80],
                                prompt=str(s.get("prompt") or ""), seconds=s.get("seconds"))
        shots = service.shots_of(project["id"])
        for s in scenes:
            if int(s["scene"]) <= have:
                editor.edit_shot(project, shots[int(s["scene"]) - 1]["id"],
                                 **{k: s[k] for k in ("prompt", "title", "seconds") if s.get(k) is not None})
    else:
        # A picture-first storyboard: each scene is one of its pictures.
        bad = sorted({n for n in numbers if n > have})
        if bad:
            raise HTTPException(400, (
                f"scene numbers must be between 1 and {have} (one per picture); got {numbers}. "
                "Add pictures first (add_file) for more scenes."))
        service.set_scenes(project, [{k: v for k, v in s.items() if k != "seconds" or not
                                      s.get("use_case")} for s in scenes])
    # Use cases: one model per job (the same list as the editor's "What happens in this shot?").
    shots = service.shots_of(project["id"])
    for s in scenes:
        if s.get("characters") is not None or s.get("wear") is not None:
            shot = shots[int(s["scene"]) - 1]
            if s.get("characters") is not None:
                editor.edit_shot(project, shot["id"], refs=[
                    r for r in (editor.resolve_ref(project["id"], str(n)) for n in s["characters"]) if r])
            if isinstance(s.get("wear"), dict):
                editor.apply_changes(project, user, [{"op": "edit_shot", "shot_id": shot["id"],
                                                      "wear": s["wear"]}])
        if s.get("use_case") is None and s.get("opts") is None:
            continue
        if s.get("use_case") is not None and s["use_case"] not in USE_CASES:
            raise HTTPException(400, f"use_case must be one of {', '.join(USE_CASES)}")
        shot = shots[int(s["scene"]) - 1]
        fields = {}
        if s.get("use_case"):
            fields["make"] = s["use_case"]
        if s.get("seconds") is not None:
            fields["seconds"] = s["seconds"]
        if isinstance(s.get("opts"), dict):
            fields["opts"] = {k: v for k, v in s["opts"].items() if k in ("layout", "who", "change")}
        editor.edit_shot(project, shot["id"], **fields)
    return _describe(project["id"], base)


def _scene_shot(project, args):
    shots = service.shots_of(project["id"])
    try:
        n = int(args.get("scene"))
    except (TypeError, ValueError):
        raise HTTPException(400, "scene must be a scene number")
    if not 1 <= n <= len(shots):
        raise HTTPException(400, f"there is no scene {n}; this project has {len(shots)}")
    return shots[n - 1]


async def _set_scene_video(user, args, base):
    """The video a motion / recast / restyle / perform scene works from."""
    from app import editor
    project = _project(user, args)
    shot = _scene_shot(project, args)
    for i in reversed(range(len(json.loads(shot["ref_videos"] or "[]")))):
        if shot["make"] in ("motion", "recast", "restyle"):
            editor.remove_ref_video(project, shot["id"], i)       # these take one video
    if args.get("from_scene"):
        src = _scene_shot(project, {"scene": args["from_scene"]})
        out = editor.add_ref_video(project, shot["id"], from_shot=src["id"])
    elif args.get("video_url"):
        name, _ctype, raw = await _fetch_public(str(args["video_url"]),
                                                editor.REF_VIDEO_UPLOAD_MB * 1024 * 1024)
        out = editor.add_ref_video(project, shot["id"], upload=(name or "video.mp4", raw))
    else:
        raise HTTPException(400, "give from_scene (a rendered scene's clip) or video_url")
    return {**out, **_describe(project["id"], base)}


async def _set_scene_voice(user, args, base):
    """A voice or song for a longtalk / talk2 scene: a studio speech or music result, or a
    public audio URL. It is added as a dialogue clip and the scene uses it."""
    from app import editor
    project = _project(user, args)
    shot = _scene_shot(project, args)
    index = 1 if int(args.get("speaker") or 1) == 2 else 0
    if args.get("speech_id"):
        row = db.one("SELECT path, text FROM speech WHERE id=? AND user_id=? AND status='succeeded'",
                     (args["speech_id"], user.id))
        if row is None or not row["path"]:
            raise HTTPException(404, "no finished speech with that id")
        name, raw = (row["text"] or "voice")[:60] + Path(row["path"]).suffix, Path(row["path"]).read_bytes()
    elif args.get("music_id"):
        row = db.one("SELECT path FROM music WHERE id=? AND user_id=? AND status='succeeded'",
                     (args["music_id"], user.id))
        if row is None or not row["path"]:
            raise HTTPException(404, "no finished song with that id")
        name, raw = "song" + Path(row["path"]).suffix, Path(row["path"]).read_bytes()
    elif args.get("audio_url"):
        name, _ctype, raw = await _fetch_public(str(args["audio_url"]), 100 * 1024 * 1024)
    else:
        raise HTTPException(400, "give speech_id, music_id or audio_url")
    out = editor.set_speaker_audio(project, shot["id"], index, name or "voice.wav", raw)
    return {**out, **_describe(project["id"], base)}


# --------------------------------------------------------------------------- characters
# The same characters, props, styles, designed voices, looks and outfits as the studio's editor
# (2026-11-25, the person: "am assuming all these capabilities are available over MCP also?").

def _char_view(pid: str, r, base: str) -> dict:
    from app import editor
    names = {x["id"]: x["name"] for x in db.query("SELECT id, name FROM prod_refs WHERE project_id=?", (pid,))}
    out = {"name": r["name"], "kind": r["kind"], "description": r["description"] or ""}
    if r["image_id"]:
        row = db.one("SELECT status FROM images WHERE id=?", (r["image_id"],))
        out["picture"] = row["status"] if row else "gone"
        if row and row["status"] == "succeeded":
            out["picture_url"] = base + service.stable_signed_path("image", r["image_id"], 86400)
            out["image_id"] = r["image_id"]
    else:
        out["picture"] = "none yet"
    goes = [names.get(x, x) for x in editor.linked_ids(pid, r["id"])]
    if goes:
        out["goes_with"] = goes
    if r["kind"] in ("character", "voice"):
        out["voice"] = ("designed" if r["voice_text"] and r["voice_path"] else
                        "sample" if r["voice_path"] else f"preset {r['speaker']}" if r["speaker"] else
                        "being designed" if r["voice_job"] else "not yet (designed when chosen)")
        if r["voice_design"]:
            out["voice_brief"] = r["voice_design"]
    if r["kind"] == "character":
        out["look_chosen"] = bool(r["approved"]) or not editor.waits_for_looks(pid)
    return out


def _my_library(user, args, base):
    from app import editor
    items = editor.library(user, None, str(args.get("query") or ""), 60)
    out = []
    for x in items:
        row = db.one("SELECT * FROM prod_refs WHERE id=?", (x["ref_id"],))
        v = _char_view(row["project_id"], row, base) if row else {}
        out.append({"from_ref_id": x["ref_id"], "kind": x["kind"], "name": x["name"],
                    "in_library": x.get("in_library", False), "from": x["production"],
                    "description": x["description"][:300],
                    **({"picture_url": v["picture_url"]} if v.get("picture_url") else {})})
    return {"library": out, "page_url": f"{base}/library"}


def _list_characters(user, args, base):
    from app import editor
    project = _project(user, args)
    rows = db.query("SELECT * FROM prod_refs WHERE project_id=? ORDER BY idx", (project["id"],))
    waiting = [r["name"] for r in rows if r["kind"] == "character" and not r["approved"]]
    out = {"project_id": project["id"], "characters": [_char_view(project["id"], r, base) for r in rows]}
    if waiting and editor.waits_for_looks(project["id"]):
        out["next"] = (f"show the person {', '.join(waiting)} (picture_url) and ask whether the looks "
                       "are right; when they say so call choose_looks. Until then no scene picture, "
                       "voice or video is made with them.")
    return out


async def _set_characters(user, args, base):
    """Add or change characters, places, props and styles by name."""
    from app import editor
    project = _project(user, args)
    pid = project["id"]
    items = args.get("characters") or []
    if not isinstance(items, list):
        raise HTTPException(400, "characters must be a list of {name, kind, description, ...}")
    changes = []
    for c in items:
        if not isinstance(c, dict) or not str(c.get("name") or "").strip():
            raise HTTPException(400, "every character needs a name")
        image_id = c.get("image_id")
        if c.get("picture_url"):
            name, _ctype, raw = await _fetch_public(str(c["picture_url"]), 30 * 1024 * 1024)
            image_id = editor._import_picture(user, name or "picture.png", raw)
        have = editor.ref_by_name(pid, c["name"])
        if have:
            op = {"op": "edit_ref", "ref_id": have["id"],
                  **{k: c[k] for k in ("description", "speaker", "kind") if c.get(k)},
                  **({"name": c["rename"]} if c.get("rename") else {}),
                  **({"voice_design": c["voice"]} if c.get("voice") else {})}
        else:
            op = {"op": "add_ref", "name": c["name"], "kind": c.get("kind") or "character",
                  **{k: c[k] for k in ("description", "speaker") if c.get(k)},
                  **({"voice": c["voice"]} if c.get("voice") else {})}
        if image_id:
            op["image_id"] = image_id
        if isinstance(c.get("goes_with"), list):
            op["with"] = c["goes_with"]
        changes.append(op)
    for n in args.get("remove") or []:
        rid = editor.resolve_ref(pid, str(n))
        if rid:
            changes.append({"op": "delete_ref", "ref_id": rid})
    res = editor.apply_changes(project, user, changes, guard=True)
    for c in items:                       # a picture the person gave chooses that look
        if c.get("image_id") or c.get("picture_url"):
            rid = editor.resolve_ref(pid, c.get("rename") or c["name"])
            if rid:
                editor.approve_refs(pid, [rid])
    out = _list_characters(user, {"project_id": pid}, base)
    if res.get("failed"):
        out["not_applied"] = res["failed"]
    return out


async def _draw_characters(user, args, base):
    """Pictures for characters/places/props/styles that have none (or `again`)."""
    from app import editor
    project = _project(user, args)
    pid = project["id"]
    want = [editor.resolve_ref(pid, str(n)) for n in args.get("names") or []] or \
        [r["id"] for r in db.query("SELECT id, image_id FROM prod_refs WHERE project_id=? "
                                   "AND kind IN ('character','location','prop','style')", (pid,))
         if not r["image_id"] or args.get("again")]
    want = [w for w in want if w]
    started = []
    for rid in want:
        await editor.make_ref_picture(project, user, rid,
                                      str(args.get("prompt") or "") if len(want) == 1 else "",
                                      args.get("model"))
        started.append(editor._ref(pid, rid)["name"])
    out = _list_characters(user, {"project_id": pid}, base)
    out["drawing"] = started
    out["next"] = ("pictures take 10-30 s each; call list_characters to see them (picture_url), "
                   "then show the person and ask them to choose") if started else "nothing to draw"
    return out


def _choose_looks(user, args, base):
    from app import editor
    project = _project(user, args)
    if args.get("person_chose") is not True:
        # 2026-12-05: looks were "chosen" three minutes after being drawn, nobody having seen them.
        raise HTTPException(400, (
            "show the person the character pictures (list_characters gives their links) and ask "
            "which look they want. Call choose_looks with person_chose=true only after they "
            "answered; until then nothing is drawn, voiced or rendered with those characters."))
    pid = project["id"]
    names = args.get("characters") or []
    ids = [editor.resolve_ref(pid, str(n)) for n in names] if names else \
        [r["id"] for r in db.query("SELECT id, kind, approved FROM prod_refs WHERE project_id=?", (pid,))
         if r["kind"] == "character" and not r["approved"]]
    n = editor.approve_refs(pid, [i for i in ids if i])
    out = _list_characters(user, {"project_id": pid}, base)
    out["chosen"] = n
    return out


async def _design_voice(user, args, base):
    from app import editor
    project = _project(user, args)
    out = await editor._t_design_voice(user, {"project_id": project["id"],
                                             "ref": args.get("character"), "voice": args.get("voice"),
                                             "expressive": bool(args.get("expressive"))}, base)
    return {**out, "next": "call list_characters in ~30 s; the character's lines are voiced again in it"}


async def _edit_picture(user, args, base):
    """Edited versions of a scene's or a character's picture; use_picture puts one in place."""
    from app import editor
    project = _project(user, args)
    ins = str(args.get("instruction") or "")
    if args.get("scene"):
        shot = _scene_shot(project, args)
        ids = await editor.edit_picture(user, editor._shot_picture_path(project["id"], shot), ins,
                                        int(args.get("count") or 2), args.get("model"))
    elif args.get("character"):
        rid = editor.resolve_ref(project["id"], str(args["character"]))
        if not rid:
            raise HTTPException(404, "no such character")
        ids = await editor.edit_ref_picture(project, user, rid, ins, int(args.get("count") or 2),
                                            args.get("model"))
    else:
        raise HTTPException(400, "give scene (a number) or character (a name)")
    rows = [await images.wait(i, IMAGE_CALL_BUDGET / max(1, len(ids))) for i in ids]
    return {"options": [_image_view(r, base, preview=True) for r in rows],
            "next": "show the person the options; use_picture puts the chosen image_id in place "
                    "(get_image if one is still generating)"}


async def _use_picture(user, args, base):
    from app import editor
    project = _project(user, args)
    image_id = str(args.get("image_id") or "")
    if not image_id:
        pic = await _picture_arg(user, args)
        if pic is None:
            raise HTTPException(400, "give the picture as `file`, `base64`, `picture_url` or `image_id`")
        image_id = editor._import_picture(user, pic[0], pic[1])
    if args.get("scene"):
        shot = _scene_shot(project, args)
        editor.set_picture(project, user, shot["id"], image_id)
    elif args.get("character"):
        rid = editor.resolve_ref(project["id"], str(args["character"]))
        if not rid:
            raise HTTPException(404, "no such character")
        editor.edit_ref(project, rid, user=user, image_id=image_id)
        editor.approve_refs(project["id"], [rid])      # the person picked it: the look is chosen
    else:
        raise HTTPException(400, "give scene (a number) or character (a name)")
    return _describe(project["id"], base)


def _draw_scene_pictures(user, args, base):
    """Each scene's picture, drawn from its characters and place (two options, the best kept)."""
    from app import editor
    project = _project(user, args)
    shots = service.shots_of(project["id"])
    only = [shots[int(n) - 1]["id"] for n in (args.get("scenes") or []) if 1 <= int(n) <= len(shots)]
    if args.get("redraw"):
        # again, with the current pipeline (same faces, master frames, the reviewer)
        for sid in only or [s["id"] for s in shots if s["asset_id"]]:
            db.run("UPDATE shots SET asset_id=NULL, status=CASE WHEN status='done' THEN 'stale' "
                   "ELSE status END WHERE id=?", (sid,))
        project = db.one("SELECT * FROM projects WHERE id=?", (project["id"],))
    _, later = editor.prepare_render(project, user, only or None, "pictures")
    out = _status(project["id"], base)
    out["drawing_scenes"] = len(later)
    out["next"] = ("drawn in the background, one picture at a time (~25 s each): call get_status "
                   "for progress; scenes whose characters' looks are not chosen wait for "
                   "choose_looks")
    return out


async def _share_to_batiyao(user, args, base):
    from app import batiyao
    if not batiyao.enabled():
        raise HTTPException(503, "Batiyao sharing is not set up on this studio")
    st = batiyao.link_of(user.id)
    if not st or not st["access_token"] or \
            not {"write:media", "write:post"} <= set((st["scopes"] or "").split()):
        return {"connected": False,
                "next": f"the person connects Batiyao once in their browser: "
                        f"{base}/auth/batiyao/connect?next=/studio , then ask again"}
    kind = str(args.get("kind") or "")
    item = str(args.get("id") or "")
    if kind == "project":
        kind = "film" if db.params_of(_project(user, {"project_id": item})).get("editor") else "project"
    return await batiyao.share(user, kind, item, str(args.get("mode") or "post"),
                               str(args.get("text") or ""), str(args.get("rating") or "sfw"),
                               "", bool(args.get("confirm_spend")))


async def _first_frame(user, project) -> str | None:
    """2026-12-12 (Batiyao phone tests): a single clip needs a starting picture, and a video
    "from words" used to fail with "upload at least one reference image". Draw it from the
    story (H3, the project's shape) and put it in. Returns the image_id, or None if not needed."""
    if project["mode"] != "single" or service.images_of(project["id"]):
        return None
    story = (project["story"] or "").strip()
    if not story:
        raise HTTPException(400, "write the story first (update_project story): what is seen, "
                                 "what moves, the camera and the sound")
    import re as _re
    seen = _re.sub(r"<\s*[Pp]icture\s*\d+\s*>", "", story)
    orientation = db.params_of(project).get("orientation") or "portrait"
    image_id = await images.create(
        user, "The opening frame of a video, one still photograph. " + seen[:1500],
        [], orientation=orientation)
    row = await images.wait(image_id, 40.0)
    if row["status"] in ("failed", "cancelled"):
        raise HTTPException(502, f"the starting picture could not be drawn: "
                                 f"{row['error'] or row['status']}; try again in a few minutes")
    if row["status"] != "succeeded":
        # 2026-12-12 (Batiyao): never an error that tells the caller to start again (that made a
        # second project). The project waits as queued; the render starts when the picture lands.
        db.touch_project(project["id"], status="queued", progress=0,
                         message="drawing the starting picture first", error=None)
        params = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (project["id"],)))
        params["_first_frame"] = image_id          # render.recover resumes this after a restart
        db.set_params(project["id"], params)
        _bg.add(t := asyncio.create_task(_render_after_picture(user, project["id"], image_id)))
        t.add_done_callback(_bg.discard)
        return image_id, True
    images.add_to_project(user, image_id, project)
    return image_id, False


_bg: set = set()


async def _render_after_picture(user, project_id: str, image_id: str) -> None:
    def clear():
        p = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (project_id,)))
        p.pop("_first_frame", None)
        db.set_params(project_id, p)
    try:
        row = await images.wait(image_id, 1800.0, poll=5.0)
        if row["status"] != "succeeded":
            raise HTTPException(502, f"the starting picture could not be drawn: "
                                     f"{row['error'] or row['status']}")
        db.touch_project(project_id, status="draft", message="")
        clear()
        project = db.one("SELECT * FROM projects WHERE id=?", (project_id,))
        images.add_to_project(user, image_id, project)
        await service.start_render(db.one("SELECT * FROM projects WHERE id=?", (project_id,)),
                                   user, None)
    except HTTPException as exc:
        clear()
        db.touch_project(project_id, status="failed", error=str(exc.detail)[:500],
                         message="the starting picture could not be drawn")
    except Exception as exc:                                   # noqa: BLE001
        log.exception("render after picture %s", project_id)
        clear()
        db.touch_project(project_id, status="failed", error=str(exc)[:300], message="failed")


async def _render_video(user, args, base):
    project = _project(user, args)
    drawn, later = (await _first_frame(user, project)) or (None, False)
    if later:
        out = _status(project["id"], base)
        out["starting_picture"] = {"image_id": drawn, "note": "the studio is drawing the first "
                                   "frame from the story; the video starts by itself after it"}
        out["next"] = "call get_status every 20-30 seconds until status is `succeeded`"
        return out
    only = args.get("scenes")
    if only is not None:
        if not isinstance(only, list) or not all(isinstance(n, int) for n in only):
            raise HTTPException(400, "scenes must be a list of scene numbers, e.g. [2, 4]")
    depth = await service.start_render(project, user, only or None)
    log.info("user %s queued %s over mcp (depth %d)", user.username, project["id"], depth)
    out = _status(project["id"], base)
    out["next"] = ("queued; call get_status every 20-30 seconds until status is `succeeded`. "
                   "Roughly 2 minutes per 5 seconds of video being generated.")
    if drawn:
        out["starting_picture"] = {"image_id": drawn,
                                   "note": "there was no picture, so the studio drew the first "
                                           "frame from the story"}
    if db.params_of(project).get("editor") and not db.one(
            "SELECT 1 FROM prod_refs WHERE project_id=? AND kind='character' LIMIT 1", (project["id"],)):
        out["note"] = ("this production has no characters, so people and creatures will look "
                       "different from scene to scene. For a series or any recurring character, use "
                       "set_characters -> draw_characters -> choose_looks first (get_guide('episode')).")
    return out


async def _get_status(user, args, base):
    project = _project(user, args)
    pid = project["id"]
    await _ensure_mix(project)
    out = _status(pid, base)
    from app import crew
    cs = crew.status(pid)
    if cs.get("stage") not in (None, "not started"):
        out["picture_crew"] = cs          # the multi-agent picture crew's stage + compact report
    return out


# Kept well under the ~100 s at which the Cloudflare edge cuts a request: past
# that the assistant gets an error page instead of an image_id to poll with.
IMAGE_CALL_BUDGET = 70.0


def _image_view(row, base: str, preview: bool = False) -> dict:
    out = {"image_id": row["id"], "status": row["status"], "prompt": row["prompt"],
           "made_from": (f"{row['sources']} source picture(s)" if row["sources"]
                         else "the prompt alone"),
           "size": f"{row['width']}x{row['height']}",
           "model": row["model"] or cfg.IMAGE_MODEL,
           **service.retention(row["updated_at"])}
    if row["seed"] is not None:
        out["seed"] = row["seed"]
    if row["notes"]:
        out["notes"] = json.loads(row["notes"])
    if row["status"] == "succeeded" and row["path"] and Path(row["path"]).exists():
        out["image_url"] = base + service.signed_path("image", row["id"], VIDEO_LINK_TTL)
        out["link_expires_in_hours"] = VIDEO_LINK_TTL // 3600
        if preview:
            out["_preview"] = images.preview_jpeg(row["path"])
    elif row["status"] in ("failed", "cancelled"):
        out["error"] = row["error"] or row["status"]
    else:
        out["progress"] = row["progress"]
        q = images.queue_info(row["id"])
        if q.get("queue_position"):
            out["queue_position"] = q["queue_position"]
        if q.get("estimated_seconds"):
            out["eta_seconds"] = q["estimated_seconds"]
        busy = render.current_project()
        out["message"] = (q.get("message") or
                          ("waiting: the GPU is making a video first" if busy and row["status"] == "queued"
                           else "waiting for the GPU" if row["status"] == "queued" else "drawing"))
        out["next"] = "still generating; call get_image with this image_id in about 10 seconds"
    return out


async def _generate_image(user, args, base):
    started = asyncio.get_running_loop().time()
    sources: list[tuple[str, bytes]] = []
    limit = cfg.MAX_UPLOAD_MB * 1024 * 1024
    ref = args.get("file")
    if isinstance(ref, dict) and ref.get("download_url"):
        name, _, raw = await _fetch_public(str(ref["download_url"]), limit)
        sources.append((str(ref.get("file_name") or name), raw))
    raw64 = args.get("base64")
    if isinstance(raw64, str) and raw64:
        if raw64.startswith("data:"):
            raw64 = raw64.partition(",")[2]
        try:
            sources.append(("base64 source", base64.b64decode(raw64, validate=False)))
        except ValueError:
            raise HTTPException(400, "base64 is not valid base64")
    for image_id in args.get("image_ids") or []:
        sources.append(images.source_from_image(user, str(image_id)))
    pictures = args.get("pictures") or []
    if pictures and not args.get("project_id"):
        raise HTTPException(400, "`pictures` are numbered within a project; pass project_id too")
    for n in pictures:
        sources.append(images.source_from_picture(user, str(args["project_id"]), n))
    urls = args.get("urls") or []
    if len(sources) + len(urls) > images.MAX_SOURCES:
        raise HTTPException(400, f"at most {images.MAX_SOURCES} source pictures per image")
    for url in urls:
        name, _, raw = await _fetch_public(str(url), limit)
        sources.append((name, raw))

    image_id = await images.create(
        user, str(args.get("prompt") or ""), sources,
        orientation=args.get("orientation"), width=args.get("width"),
        height=args.get("height"), seed=args.get("seed"), model=args.get("model"))
    log.info("user %s started image %s (%d source(s))", user.username, image_id, len(sources))
    spent = asyncio.get_running_loop().time() - started
    row = await images.wait(image_id, max(5.0, IMAGE_CALL_BUDGET - spent))
    return _image_view(row, base, preview=True)


async def _get_image(user, args, base):
    row = images.owned_image(user, str(args.get("image_id") or ""))
    row = await images.refresh(row["id"])
    return _image_view(row, base, preview=True)


def _list_images(user, args, base):
    rows = db.query("SELECT * FROM images WHERE user_id=? ORDER BY created_at DESC LIMIT 30",
                    (user.id,))
    return {"images": [_card(_image_view(r, base), r["prompt"], "image_url") for r in rows]}


def _card(view: dict, title: str, url_key: str) -> dict:
    """A listing entry as Batiyao shows it: title + one https url first, then the rest."""
    return {"title": (title or "")[:60], **({"url": view[url_key]} if view.get(url_key) else {}),
            **view}


def _queue_note(out: dict, kind: str, row, tool: str, key: str) -> None:
    """Where a queued speech/music job stands, so the assistant can tell the person."""
    pos = gpuqueue.position(kind, row["id"])
    if pos is not None:
        out["queue_position"] = pos
    if row["message"] and row["message"] not in ("queued", "generating"):
        out["waiting_for"] = row["message"]
    out["next"] = (f"{'queued' if row['status'] == 'queued' else 'generating'}; call {tool} "
                   f"with this {key} in about 20 seconds — it runs when the GPU is free")


SPEECH_CALL_BUDGET = 70.0


def _speech_view(row, base: str) -> dict:
    out = {"speech_id": row["id"], "status": row["status"], "text": row["text"],
           "voice": row["voice"] if row["voice"] != "clone" else "cloned from a reference clip",
           "language": row["language"], **service.retention(row["updated_at"])}
    if row["instruct"]:
        out["instruct"] = row["instruct"]
    p = speech.params(row)
    for k in ("match", "temperature", "seed"):
        if p.get(k) is not None:
            out[k] = p[k]
    if row["voice"] == "clone" and row["reference_text"]:
        out["reference_transcript_used"] = row["reference_text"]
    if row["status"] == "succeeded" and row["path"] and Path(row["path"]).exists():
        out["audio_url"] = base + service.signed_path("speech", row["id"], VIDEO_LINK_TTL)
        out["link_expires_in_hours"] = VIDEO_LINK_TTL // 3600
        if row["duration_s"]:
            out["duration_s"] = round(row["duration_s"], 1)
    elif row["status"] == "failed":
        out["error"] = row["error"] or "failed"
    else:
        _queue_note(out, "speech", row, "get_speech", "speech_id")
    return _job_words(out)


def _job_words(out: dict) -> dict:
    """2026-12-12 (Batiyao): one set of status words everywhere -- queued / running / succeeded /
    failed. Speech and music rows say "generating"; a client that did not know that word stopped
    polling a song that finished two minutes later. The row keeps its own word."""
    if out.get("status") == "generating":
        out["status"] = "running"
        out.setdefault("message", "generating")
    return out


async def _generate_speech(user, args, base):
    started = asyncio.get_running_loop().time()
    limit = cfg.MAX_UPLOAD_MB * 1024 * 1024
    reference = None
    ref, raw64, url = args.get("file"), args.get("reference_base64"), args.get("reference_url")
    if sum(bool(x) for x in (ref, raw64, url)) > 1:
        raise HTTPException(400, "give one reference clip: `file`, `reference_base64` or "
                                 "`reference_url`")
    if isinstance(ref, dict) and ref.get("download_url"):
        _, _, reference = await _fetch_public(str(ref["download_url"]), limit)
    elif isinstance(raw64, str) and raw64:
        if raw64.startswith("data:"):
            raw64 = raw64.partition(",")[2]
        try:
            reference = base64.b64decode(raw64, validate=False)
        except ValueError:
            raise HTTPException(400, "reference_base64 is not valid base64")
    elif isinstance(url, str) and url:
        _, _, reference = await _fetch_public(url, limit)
    if args.get("reference_text") and reference is None:
        raise HTTPException(400, "reference_text goes with a reference clip; none was given")

    ids = await speech.create(
        user, str(args.get("text") or ""), speaker=args.get("speaker"),
        language=args.get("language"), instruct=args.get("instruct"),
        reference=reference, reference_text=args.get("reference_text"),
        match=args.get("match"), temperature=args.get("temperature"), seed=args.get("seed"),
        takes=args.get("takes") or 1, meter=args.get("meter"))
    log.info("user %s started speech %s (%s)", user.username, ",".join(ids),
             "clone" if reference is not None else args.get("speaker") or "default")
    spent = asyncio.get_running_loop().time() - started
    rows = []
    for speech_id in ids:
        left = SPEECH_CALL_BUDGET - (asyncio.get_running_loop().time() - started)
        rows.append(await speech.wait(speech_id, max(1.0, left)))
    if len(rows) == 1:
        return _speech_view(rows[0], base)
    return {"takes": [_speech_view(r, base) for r in rows],
            "note": "several takes of the same text with different seeds — listen and keep "
                    "the best; repeat one with its seed"}


def _get_speech(user, args, base):
    return _speech_view(speech.owned(user, str(args.get("speech_id") or "")), base)


def _list_speech(user, args, base):
    rows = db.query("SELECT * FROM speech WHERE user_id=? ORDER BY created_at DESC LIMIT 30",
                    (user.id,))
    return {"speech": [_card(_speech_view(r, base), r["text"], "audio_url") for r in rows]}


MUSIC_CALL_BUDGET = 70.0


def _music_view(row, base: str) -> dict:
    p = json.loads(row["params"])
    out = {"music_id": row["id"], "status": row["status"], "task": row["task"],
           "title": row["title"], **service.retention(row["updated_at"])}
    for k in ("description", "style", "language", "duration", "track"):
        if p.get(k):
            out[f"requested_{k}"] = p[k]
    if p.get("instrumental"):
        out["instrumental"] = True
    if row["status"] == "succeeded" and row["path"] and Path(row["path"]).exists():
        out["audio_url"] = base + service.signed_path("music", row["id"], VIDEO_LINK_TTL)
        out["link_expires_in_hours"] = VIDEO_LINK_TTL // 3600
        if row["duration_s"]:
            out["duration_s"] = row["duration_s"]
        m = music.meta(row)
        out.update({k: m[k] for k in ("lyrics", "style", "bpm", "key", "seed") if m.get(k)})
        out["model_used"] = m.get("engine") if m.get("engine") in ("flash", "diffsynth") else "ace-step"
        if m.get("note"):
            out["model_note"] = m["note"]
        if m.get("band"):
            out["band"] = [b["label"] for b in m["band"] if not b.get("muted")]
            out["tuning"] = m.get("tuning")
            if m.get("why"):
                out["why_these_instruments"] = m["why"]
        if m.get("takes"):
            out["takes"] = [{"take": t["n"], "is_the_song": t["n"] == m["take"],
                             "audio_url": f"{out['audio_url']}?take={t['n']}"} for t in m["takes"]]
            out["tuning"] = m.get("tuning")
            out["why_this_band"] = m.get("why")
            out["to_choose"] = ("audio_url is the take in use. Give the person all the takes; they "
                                f"keep one, change the levels or ask for more at {base}/music")
    elif row["status"] == "failed":
        out["error"] = row["error"] or "failed"
    else:
        _queue_note(out, "music", row, "get_music", "music_id")
    return _job_words(out)


async def _audio_arg(user, args, prefix: str, limit: int) -> bytes | None:
    """One audio input given as <prefix>_music_id / _speech_id / _file / _base64 / _url."""
    given = [k for k in ("music_id", "speech_id", "file", "base64", "url")
             if args.get(f"{prefix}_{k}")]
    if len(given) > 1:
        raise HTTPException(400, f"give one {prefix} track, not several")
    if not given:
        return None
    kind, value = given[0], args[f"{prefix}_{given[0]}"]
    if kind == "music_id":
        return music.source_from_music(user, str(value), str(args.get("task") or ""))
    if kind == "speech_id":
        row = speech.owned(user, str(value))
        if row["status"] != "succeeded" or not row["path"]:
            raise HTTPException(400, f"speech {row['id']} is not finished")
        return Path(row["path"]).read_bytes()
    if kind == "file":
        if not isinstance(value, dict) or not value.get("download_url"):
            raise HTTPException(400, f"{prefix}_file needs a download_url")
        return (await _fetch_public(str(value["download_url"]), limit))[2]
    if kind == "base64":
        raw64 = str(value)
        if raw64.startswith("data:"):
            raw64 = raw64.partition(",")[2]
        try:
            return base64.b64decode(raw64, validate=False)
        except ValueError:
            raise HTTPException(400, f"{prefix}_base64 is not valid base64")
    return (await _fetch_public(str(value), limit))[2]


async def _generate_music(user, args, base):
    started = asyncio.get_running_loop().time()
    limit = 50 * 1024 * 1024
    source = await _audio_arg(user, args, "source", limit)
    reference = await _audio_arg(user, args, "reference", limit)
    music_id = await music.create(
        user, task=str(args.get("task") or ("describe" if args.get("description") and not
                                             (args.get("lyrics") or args.get("style"))
                                             else "custom")),
        description=args.get("description") or "", style=args.get("style") or "",
        lyrics=args.get("lyrics") or "", instrumental=bool(args.get("instrumental")),
        language=args.get("language"), duration=args.get("duration"), bpm=args.get("bpm"),
        key=args.get("key") or "", time_signature=str(args.get("time_signature") or ""),
        seed=args.get("seed"), strength=args.get("strength"), start=args.get("start"),
        end=args.get("end"), track=args.get("track") or "",
        instruments=(args.get("band") if args.get("task") == sing.TASK
                     else args.get("instruments")) or [],
        tuning=args.get("tuning"), band_style=args.get("band_style"), add_seconds=args.get("add_seconds"),
        title=args.get("title") or "", source=source,
        source_music_id=args.get("source_music_id") or None, reference=reference,
        model=args.get("model"))
    log.info("user %s queued music %s (%s, %s)", user.username, music_id, args.get("task"),
             args.get("model") or music.DEFAULT_MODEL)
    spent = asyncio.get_running_loop().time() - started
    row = await music.wait(music_id, max(5.0, MUSIC_CALL_BUDGET - spent))
    return _music_view(row, base)


def _get_music(user, args, base):
    return _music_view(music.owned(user, str(args.get("music_id") or "")), base)


def _list_music(user, args, base):
    rows = db.query("SELECT * FROM music WHERE user_id=? ORDER BY created_at DESC LIMIT 30",
                    (user.id,))
    return {"music": [_card(_music_view(r, base), r["title"] or "Song", "audio_url") for r in rows]}


def _cancel_render(user, args, base):
    project = _project(user, args)
    if not service.is_rendering(project):
        raise HTTPException(409, "this project is not rendering")
    if render.request_cancel(project["id"]):
        db.touch_project(project["id"], message="cancelling…")
    return _status(project["id"], base)


_PID = {"project_id": {"type": "string", "description": "A project id, e.g. prj_1a2b…"}}
_MODE = {"type": "string", "enum": list(service.MODES),
         "description": "storyboard = WITH scenes (one picture per scene, joined). "
                        "single = WITHOUT scenes (one clip, pictures are references, has sound)."}



# --------------------------------------------------------------------------- voices
# Thin wrappers over app.voices (the same rules the /v1 API applies). Creating a voice
# and uploading recordings are deliberately NOT tools: the person attests and uploads
# in their own browser, never an assistant acting for them.

VOICE_CALL_BUDGET = 70.0


def _voice_brief(v: dict) -> dict:
    out = {"voice_id": v["id"], "name": v["name"], "status": v["status"],
           "recordings": v["dataset"]["clips_ok"],
           "minutes_singing": round(v["dataset"]["singing_s"] / 60, 1),
           "minutes_speech": round(v["dataset"]["speech_s"] / 60, 1),
           "kept": v["kept"]}
    if v["dataset"]["minutes_needed"]:
        out["minutes_still_needed"] = v["dataset"]["minutes_needed"]
    if v["status"] == "training":
        out["training"] = {k: v["training"][k] for k in ("epochs_done", "epochs_target",
                                                         "message", "queue_position")}
    if v["profile"]:
        p = v["profile"]
        out["profile"] = {"voice_type": p["voice_type"], "range": p["range"],
                          "vibrato": p["vibrato"], "style_caption": p["style_caption"]}
    if v["last_error"]:
        out["last_error"] = v["last_error"]
    st = v.get("style_model")
    if st:
        out["singing_style"] = {"status": st["status"], "songs_confirmed": st["songs_confirmed"],
                                "training_window": st["training"]["window"]}
    return out


def _list_voices(user, args, base):
    rows = db.query("SELECT * FROM voices WHERE user_id=? ORDER BY created_at DESC", (user.id,))
    out = {"voices": [_voice_brief(voices.voice_view(r)) for r in rows]}
    if not rows:
        out["how_to_start"] = (f"Voices are created in the browser: send the person to "
                               f"{base}/voices to create one and upload their recordings.")
    return out


def _get_voice(user, args, base):
    return _voice_brief(voices.voice_view(voices.owned(user, str(args.get("voice_id") or ""))))


def _voice_upload_link(user, args, base):
    if args.get("voice_id"):
        v = voices.owned(user, str(args["voice_id"]))
        return {"url": f"{base}/voices/{v['id']}",
                "tell_the_person": "Open this page, signed in, to upload or record your own voice. "
                                   "Only your own voice, or one you have permission to use."}
    return {"url": f"{base}/voices",
            "tell_the_person": "Open this page, signed in, to create a voice (you confirm it is "
                               "yours) and upload or record your singing."}


def _train_voice(user, args, base):
    jid = voices.start_training(user, str(args.get("voice_id") or ""),
                                str(args.get("quality") or "standard"))
    return {"job_id": jid, "status": "queued",
            "note": "Training runs in short slices on the shared GPU — usually 20-40 minutes in "
                    "all. Check with get_voice every few minutes."}


async def _wait_job(job_id: str, budget: float, started: float):
    loop = asyncio.get_running_loop()
    while True:
        row = db.one("SELECT * FROM voice_jobs WHERE id=?", (job_id,))
        if row["status"] in ("succeeded", "failed") or loop.time() - started > budget:
            return row
        await asyncio.sleep(2)


def _job_out(row, base: str) -> dict:
    j = voices.job_view(row, base)
    out = _job_words({"job_id": j["id"], "kind": j["kind"], "status": j["status"],
                      "deleted_on": j["deleted_on"]})
    if j.get("result"):
        out.update({k: v for k, v in j["result"].items() if v not in (None, {}, "")})
        out["link_expires_in_hours"] = 7 * 24
        out["keep_a_copy"] = "Download it: files are deleted 90 days after they're made."
    elif j["status"] == "failed":
        out["error"] = j["error"] or "failed"
    else:
        out["message"] = j["message"]
        if j["queue_position"]:
            out["queue_position"] = j["queue_position"]
        out["next"] = "Call get_voice_job with this job_id every ~20 s until it has succeeded."
    return out


async def _resing_song(user, args, base):
    started = asyncio.get_running_loop().time()
    source = await _audio_arg(user, args, "source", 100 * 1024 * 1024)
    params = {"key": str(args.get("key", "auto")),
              "keep_backing_vocals": args.get("keep_backing_vocals", True) is not False}
    jid = await voices.use(user, str(args.get("voice_id") or ""), "resing", params, source)
    return _job_out(await _wait_job(jid, VOICE_CALL_BUDGET, started), base)


async def _sing_song(user, args, base):
    started = asyncio.get_running_loop().time()
    params = {k: args.get(k) for k in ("description", "lyrics", "style", "language",
                                       "duration_s", "seed", "use_style_model", "style_strength")
              if args.get(k) not in (None, "")}
    jid = await voices.use(user, str(args.get("voice_id") or ""), "song", params)
    return _job_out(await _wait_job(jid, VOICE_CALL_BUDGET, started), base)


async def _speak_as_voice(user, args, base):
    started = asyncio.get_running_loop().time()
    params = {k: args.get(k) for k in ("text", "language", "delivery") if args.get(k)}
    jid = await voices.use(user, str(args.get("voice_id") or ""), "speech", params)
    return _job_out(await _wait_job(jid, VOICE_CALL_BUDGET, started), base)


def _get_voice_job(user, args, base):
    return _job_out(voices.owned_job(user, str(args.get("job_id") or "")), base)


# --------------------------------------------------------------------------- podcasts
# A researched, fact-checked two-host debate that lands in the editor as a production with
# InfiniteTalk shots (app/podcast.py). The person: "our assistant should be able to help
# initiate this workflow if user simply chats through it".

def _podcast_out(row, base: str, full: bool = False) -> dict:
    from app import podcast
    v = podcast.view(row, full=True)
    out = {k: v[k] for k in ("podcast_id", "title", "topic", "status", "message", "progress",
                             "hosts", "minutes", "deleted_on") if k in v}
    # 2026-12-12 (Batiyao's MCP guide): status speaks queued / running / succeeded / failed; the
    # pipeline's own step name stays in `stage`. The `next` texts below still key on the row.
    if row["status"] == "done":
        out["status"] = "succeeded"
    elif row["status"] in ("researching", "debating", "writing", "building"):
        out["status"], out["stage"] = "running", row["status"]
    out["page_url"] = f"{base}/podcast/{row['id']}"
    if v.get("error"):
        out["error"] = v["error"]
    if v.get("project_id"):
        out["project_id"] = v["project_id"]
        out["editor_url"] = base + v["editor_path"]
    out["sources_read"] = len(v.get("sources") or [])
    if v.get("orchestrator") and (full or row["status"] == "review_points"):
        out["debate_points"] = v["orchestrator"]["points"]
    if full or row["status"] == "review_research":
        for side in ("a", "b"):
            fc = v.get(f"{side}_factcheck")
            if fc:
                out[f"{side}_fact_checks"] = [f"[{x['status']}] {x['statement']}" for x in fc["verdicts"]]
    if full and v.get("script"):
        out["script"] = [{"segment": s["title"], "lines": [f"{l['speaker']}: {l['text']}" for l in s["lines"]]}
                         for s in v["script"]]
    out["next"] = {
        "review_research": "the research is ready for the person to review (page_url); when they "
                           "are happy call continue_podcast",
        "review_points": "the debate points are ready for the person to review or edit; call "
                         "continue_podcast (with `points` if they changed them)",
        "done": "it is in the editor (editor_url): the person chooses the hosts' looks there; "
                "their voices are designed and every line voiced, then the shot pictures are "
                "drawn and the InfiniteTalk shots rendered",
        "failed": "call retry_podcast to continue from where it stopped",
    }.get(row["status"], "researching and writing; check again with get_podcast in a minute or two "
                         "(a podcast takes ~10-25 minutes)")
    return out


def _make_podcast(user, args, base):
    from app import agent, podcast
    thread = str(args.pop("_thread", "") or "") or None
    if thread:
        row = db.one("SELECT user_id FROM agent_threads WHERE id=?", (thread,))
        thread = thread if row and row["user_id"] == user.id else None
    pid = podcast.create(user, args, thread_id=thread)
    return _podcast_out(db.one("SELECT * FROM podcasts WHERE id=?", (pid,)), base)


def _get_podcast(user, args, base):
    from app import podcast
    return _podcast_out(podcast.owned(user, str(args.get("podcast_id") or "")), base,
                        full=bool(args.get("full")))


def _list_podcasts(user, args, base):
    rows = db.query("SELECT * FROM podcasts WHERE user_id=? ORDER BY created_at DESC LIMIT 20",
                    (user.id,))
    return {"podcasts": [_card({k: v for k, v in _podcast_out(r, base).items() if k != "next"},
                               r["title"] or r["topic"], "page_url") for r in rows]}


def _continue_podcast(user, args, base):
    from app import podcast
    podcast.proceed(user, str(args.get("podcast_id") or ""), args.get("points"))
    return _get_podcast(user, args, base)


def _cancel_podcast(user, args, base):
    from app import podcast
    podcast.cancel(user, str(args.get("podcast_id") or ""))
    return _get_podcast(user, args, base)


async def _recast_podcast_hosts(user, args, base):
    from app import podcast
    names = args.get("hosts") if isinstance(args.get("hosts"), list) else []
    await podcast.recast_hosts(user, str(args.get("podcast_id") or ""), names)
    return _get_podcast(user, args, base)


def _retry_podcast(user, args, base):
    from app import podcast
    podcast.retry(user, str(args.get("podcast_id") or ""))
    return _get_podcast(user, args, base)


# 2026-12-12 (Batiyao phone tests): every tool states all four hints. Idempotent = calling it
# again with the same arguments changes nothing more; open world = it reaches outside the studio
# (fetches a public link, reads the web, posts to Batiyao).
IDEMPOTENT = {"update_project", "set_scenes", "set_scene_voice", "set_scene_video",
              "choose_looks", "set_cut_look", "cancel_render", "cancel_podcast", "use_picture"}
OPEN_WORLD = {"make_video", "add_media", "add_footage", "add_file", "set_scene_video", "set_scene_voice",
              "generate_image", "generate_speech", "generate_music", "resing_song",
              "make_podcast", "share_to_batiyao", "use_picture", "add_character_sheet"}


def _tool(name, title, description, handler, properties=None, required=(), *,
          read_only=False, destructive=False, meta=None):
    return {
        "handler": handler,
        "spec": {
            **({"_meta": meta} if meta else {}),
            "name": name, "title": title, "description": description,
            "inputSchema": {"type": "object", "properties": properties or {},
                            "required": list(required), "additionalProperties": False},
            "annotations": {"title": title, "readOnlyHint": read_only,
                            "destructiveHint": destructive,
                            "idempotentHint": read_only or name in IDEMPOTENT,
                            "openWorldHint": name in OPEN_WORLD},
        },
    }


async def _footage(user, args, base):
    from app import editor
    editor.production(user, str(args.get("project_id") or ""))
    return await editor._t_footage(user, args, base)


async def _add_footage(user, args, base):
    """The person's own videos, photos or a song, by public URL (up to 20 at a time)."""
    from app import editor, footage
    project = editor.production(user, str(args.get("project_id") or ""))
    urls = args.get("urls")
    if not isinstance(urls, list) or not urls or len(urls) > 20:
        raise HTTPException(400, "urls must be a list of 1-20 public http(s) links")
    added = []
    for u in urls:
        name, mime, data = await _fetch_public(str(u), 500 * 1024 * 1024)
        added.append(footage.add_bytes(project["id"], user, name, mime, data))
    return {"added": added, "note": "Each file is prepared and watched by the studio (about a "
            "minute per few clips); check footage for status, then make_cut. Larger files (up to "
            "2 GB) go in through the editor's Footage tab.",
            "editor_url": f"{base}/edit/{project['id']}?view=footage"}


async def _make_cut(user, args, base):
    from app import editor
    editor.production(user, str(args.get("project_id") or ""))
    out = await editor._t_make_cut(user, args, base)
    out["editor_url"] = f"{base}/edit/{args['project_id']}?view=footage"
    return out


async def _footage_library(user, args, base):
    from app import editor
    editor.production(user, str(args.get("project_id") or ""))
    return await editor._t_library(user, args, base)


async def _list_templates(user, args, base):
    from app import editor
    editor.production(user, str(args.get("project_id") or ""))
    return await editor._t_templates(user, args, base)


async def _design_template(user, args, base):
    from app import editor
    editor.production(user, str(args.get("project_id") or ""))
    out = await editor._t_design_template(user, args, base)
    out["editor_url"] = f"{base}/edit/{args['project_id']}?view=footage"
    return out


async def _set_cut_look(user, args, base):
    from app import editor
    editor.production(user, str(args.get("project_id") or ""))
    out = await editor._t_cut_look(user, args, base)
    out["editor_url"] = f"{base}/edit/{args['project_id']}?view=footage"
    return out


async def _swap_footage(user, args, base):
    from app import editor
    editor.production(user, str(args.get("project_id") or ""))
    return await editor._t_swap_footage(user, args, base)


async def _picture_arg(user, args) -> tuple[str, bytes] | None:
    """A picture handed over as `file` (ChatGPT's conversation file), `base64`, `picture_url` or
    `image_id`: (name, bytes), or None if none was given."""
    limit = 30 * 1024 * 1024
    ref, raw64 = args.get("file"), args.get("base64")
    if isinstance(ref, dict) and ref.get("download_url"):
        name, _c, raw = await _fetch_public(str(ref["download_url"]), limit)
        return str(ref.get("file_name") or name or "picture.png"), raw
    if isinstance(ref, str) and ref.startswith(("http://", "https://")):
        name, _c, raw = await _fetch_public(ref, limit)
        return name or "picture.png", raw
    if args.get("picture_url"):
        name, _c, raw = await _fetch_public(str(args["picture_url"]), limit)
        return name or "picture.png", raw
    if isinstance(raw64, str) and raw64:
        if raw64.startswith("data:"):
            raw64 = raw64.partition(",")[2]
        try:
            return "picture.png", base64.b64decode(raw64, validate=False)
        except ValueError:
            raise HTTPException(400, "base64 is not valid base64")
    if args.get("image_id"):
        row = images.owned_image(user, str(args["image_id"]))
        if not row["path"] or not Path(row["path"]).exists():
            raise HTTPException(400, "that image is not finished yet; call get_image first")
        return f"{row['id']}.png", Path(row["path"]).read_bytes()
    return None


async def _add_character_sheet(user, args, base):
    from app import charsheet
    project = _project(user, args)
    if not db.params_of(project).get("editor"):
        raise HTTPException(400, "characters and places belong to editor productions "
                                 "(create_project with a format)")
    pic = await _picture_arg(user, args)
    if pic is None:
        raise HTTPException(400, "give the sheet as `file` (a picture in this conversation), "
                                 "`base64`, `picture_url` or `image_id`")
    kind = str(args.get("kind") or "")
    if kind and kind not in ("character", "location", "prop"):
        raise HTTPException(400, "kind must be character, location or prop")
    out = await charsheet.import_sheet(
        project, user, pic[1], name=str(args.get("name") or ""), kind=kind,
        description=str(args.get("description") or ""), voice=str(args.get("voice") or ""),
        person_chose=args.get("person_chose") is True, filename=pic[0])
    chars = _list_characters(user, {"project_id": project["id"]}, base)
    out["characters"] = chars.get("characters", chars)
    out["next"] = ("show the person the result (the character's picture links above). "
                   + ("" if out.get("look_chosen") or out["kind"] != "character" else
                      "When they approve it, call choose_looks(person_chose=true). ")
                   + "Then set_scenes with each scene's `characters`, and set_lines for what "
                     "they say.")
    return out


async def _set_lines(user, args, base):
    """Spoken lines under scenes, each in its speaker's own voice (2026-12-05)."""
    from app import editor
    project = _project(user, args)
    pid = project["id"]
    if not db.params_of(project).get("editor"):
        raise HTTPException(400, "lines belong to editor productions; for an older storyboard use "
                                 "generate_speech + add_file(speech_id) as its soundtrack")
    lines = args.get("lines")
    if not isinstance(lines, list) or not lines or len(lines) > 200:
        raise HTTPException(400, "lines must be a list of 1-200 {scene, speaker, text}")
    shots = service.shots_of(pid)
    plan, problems = [], []
    for i, ln in enumerate(lines, 1):
        if not isinstance(ln, dict) or not str(ln.get("text") or "").strip():
            problems.append(f"line {i}: needs text")
            continue
        try:
            n = int(ln.get("scene"))
        except (TypeError, ValueError):
            problems.append(f"line {i}: scene must be a number")
            continue
        if not 1 <= n <= len(shots):
            problems.append(f"line {i}: there is no scene {n} (1..{len(shots)})")
            continue
        who = str(ln.get("speaker") or "").strip()
        rid = editor.resolve_ref(pid, who) if who else None
        if who and not rid:
            problems.append(f"line {i}: no character or narrator called {who!r} -- add them with "
                            "set_characters (a narrator: kind voice) first")
            continue
        plan.append((shots[n - 1]["id"], str(ln["text"]).strip()[:1200], rid,
                     str(ln.get("delivery") or "")[:300]))
    if problems:
        raise HTTPException(400, "nothing added: " + "; ".join(problems[:12]))
    added = [editor.add_script(project, sid, text, rid, instruct) for sid, text, rid, instruct in plan]
    return {"lines_added": len(added), "clip_ids": added,
            "note": ("each line is voiced automatically in its speaker's own voice (a character "
                     "without one gets a voice designed from its description first); lip-sync, "
                     "longtalk and talk2 scenes speak the lines under them. Check progress with "
                     "get_project; the person can listen in the editor."),
            "editor_url": f"{base}/edit/{pid}"}


def _review_scenes(user, args, base):
    """The studio's own verdicts + ONE contact sheet of every scene (2026-12-05)."""
    from app import review
    project = _project(user, args)
    out = review.review(project["id"])
    if args.get("sheet", True):
        sheet = review.contact_sheet(project["id"], 1280)
        if sheet:
            out["_preview"] = sheet
    out["editor_url"] = f"{base}/edit/{project['id']}"
    out["next"] = ("critique what you see: send every fix in ONE revise_scenes call; the studio "
                   "applies, re-judges and keeps the better picture")
    return out


def _revise_scenes(user, args, base):
    from app import review
    project = _project(user, args)
    notes = args.get("notes")
    if not isinstance(notes, list) or not notes or len(notes) > 30:
        raise HTTPException(400, "notes must be a list of 1-30 {scene, note, redraw?}")
    return review.revise(project, user, notes)


import re as _re_mv
_THIN = _re_mv.compile(r"^\s*(please\s+)?(animate|bring|make)\b.*\b(this|it|picture|photo|image|life|move)\b.*$",
                       _re_mv.I)


async def _make_video(user, args, base):
    """2026-12-12 (Batiyao's MCP guide: "a few tools shaped like whole jobs"): one call makes a
    video -- from words, from a picture, or by restyling the person's own video -- and returns at
    once with project_id for get_status. The fine-grained tools stay for everything else."""
    from app import editor
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(400, "say what the video shows, or for a video file, the new look")
    limit = max(cfg.MAX_UPLOAD_MB, editor.REF_VIDEO_UPLOAD_MB) * 1024 * 1024
    name, ctype, raw = str(args.get("filename") or ""), "", None
    ref, raw64 = args.get("file"), args.get("base64")
    if isinstance(ref, dict) and ref.get("download_url"):
        n, ctype, raw = await _fetch_public(str(ref["download_url"]), limit)
        name = name or str(ref.get("file_name") or ref.get("name") or n)
        ctype = str(ref.get("mime_type") or ctype)
    elif isinstance(raw64, str) and raw64:
        try:
            raw = base64.b64decode(raw64.partition(",")[2] if raw64.startswith("data:") else raw64)
        except ValueError:
            raise HTTPException(400, "base64 is not valid base64")
    video = raw is not None and _is_video(name, ctype, raw)
    title = str(args.get("title") or "").strip() or prompt[:60]
    if not video and len(prompt.split()) <= 6:
        # 2026-12-12 (Batiyao phone tests): people often say only "animate this"; a thin prompt
        # gets gentle, natural movement instead of a near-still clip.
        has_picture = raw is not None or bool(args.get("image_id"))
        prompt = ((f"{prompt}. " if not has_picture or not _THIN.match(prompt) else "") +
                  "Gentle, natural movement: what is in the picture moves the way it naturally "
                  "would, a soft breeze, small lifelike motions; the camera drifts slowly in; "
                  "natural ambient sound.")
    pid = service.create_project(user, title, "storyboard" if video else "single",
                                 "" if video else prompt)
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    orientation = args.get("orientation")
    seconds = args.get("seconds")
    if video:
        if orientation in service.SIZES:
            service.save_settings(project, orientation=orientation)
        _add_video(user, db.one("SELECT * FROM projects WHERE id=?", (pid,)), name or "video.mp4",
                   raw, prompt, base)
    else:
        service.save_settings(project, orientation=orientation if orientation in service.SIZES
                              else None,
                              seconds=int(seconds) if isinstance(seconds, (int, float)) else None)
        project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
        if args.get("image_id"):
            images.add_to_project(user, str(args["image_id"]), project)
        elif raw is not None:
            if len(raw) > cfg.MAX_UPLOAD_MB * 1024 * 1024:
                raise HTTPException(413, f"pictures up to {cfg.MAX_UPLOAD_MB} MB")
            service.add_files(project, [(name or "picture.png", ctype, raw)])
    out = await _render_video(user, {"project_id": pid}, base)
    out["made_from"] = ("your video, restyled" if video else "your picture" if
                        (raw is not None or args.get("image_id")) else "the words alone")
    return out


def _get_guide(user, args, base):
    return agentguide.guide(str(args.get("topic") or ""))


TOOLS = [
    _tool("get_guide", "How to use Story Studio",
          "The step-by-step recipe for a job, with the rules that keep the person's work safe. "
          "Call it BEFORE starting an episode, podcast or footage cut. topic: "
          + ", ".join(agentguide.TOPICS) + " (omit for the list).",
          _get_guide,
          {"topic": {"type": "string", "enum": list(agentguide.TOPICS)}}, [], read_only=True),
    _tool("list_projects", "List projects",
          "List the signed-in person's video projects, newest first, with each one's mode "
          "(storyboard = with scenes, single = without) and whether it has a finished video.",
          _list_projects, read_only=True),
    _tool("get_project", "Get a project",
          "Everything about one project: story, settings, pictures, each scene's prompt, render "
          "status, and a download link for the finished video. Read this before regenerating.",
          _get_project, _PID, ["project_id"], read_only=True),
    _tool("create_project", "Create a project",
          "Starts a new, empty project: no video is made by this call. It returns project_id; "
          "nothing is made until render_video. Next: add_file a picture (or a video to restyle), or for a clip from "
          "words alone call render_video straight away -- it draws the starting picture. "
          "Choose its shape "
          "HERE, first, and draw every picture for it in that same shape (generate_image "
          "orientation = this orientation) -- a picture of another shape is cropped to fit.",
          _create_project,
          {"title": {"type": "string"}, "mode": _MODE,
           "format": {"type": "string",
                      "enum": ["film", "episode", "short", "explainer", "music", "free"],
                      "description": "What kind of production (storyboard only; a podcast is "
                                     "make_podcast instead). The result's format_basics says how "
                                     "that kind is structured and shot: follow it."},
           "answers": {"type": "object",
                       "description": "The person's choices for that kind, e.g. {\"minutes\": 3, "
                                      "\"genre\": \"drama\"}."},
           "aspect": {"type": "string", "enum": ["9:16", "16:9", "1:1", "2.39:1"],
                      "description": "The film's shape, as in the New production form: 9:16 "
                                     "vertical, 16:9 widescreen, 1:1 square, 2.39:1 cinema "
                                     "(rendered 16:9, cropped to scope on export). Overrides "
                                     "orientation. Draw pictures in the matching orientation "
                                     "(2.39:1 -> landscape)."},
           "orientation": {"type": "string", "enum": list(service.SIZES),
                           "description": "The film's shape: landscape 864x480 (16:9, most "
                                          "films and storybooks), portrait 480x864 (9:16, phone "
                                          "videos), square 640x640. If the person did not say, "
                                          "pick what suits the request."},
           "story": {"type": "string",
                     "description": "Storyboard: the story to split into scenes. Single: the "
                                    "prompt itself — motion, camera and sound."},
           "new_version": {"type": "boolean",
                           "description": "Only when the person explicitly asked for a SEPARATE "
                                          "new production next to an existing one with the same "
                                          "title or story. Otherwise fix the existing one in place."}},
          ["title", "mode"]),
    _tool("update_project", "Change story or settings",
          "Change a project's title, story or settings; anything left out is kept. Setting "
          "`mode` switches the same pictures and story between WITH scenes (storyboard) and "
          "WITHOUT scenes (single) — then call render_video to regenerate it that way. "
          "Nothing is rendered by this call.",
          _update_project,
          {**_PID, "title": {"type": "string"},
           "story": {"type": "string",
                     "description": "Storyboard: raw material for plan_scenes. Single: the "
                                    "prompt sent to the model; refer to pictures as "
                                    "<Picture 1>, <Picture 2>…"},
           "mode": _MODE,
           "orientation": {"type": "string", "enum": list(service.SIZES),
                           "description": "portrait 480x864, landscape 864x480, square 640x640"},
           "seconds": {"type": "integer", "minimum": 1, "maximum": 15,
                       "description": "Single: clip length, up to 15. Storyboard: length given "
                                      "to newly planned scenes, up to 11 (existing scenes keep "
                                      "theirs). Longer values are cut to the limit."},
           "match_cuts": {"type": "boolean",
                          "description": "Storyboard only: each scene ends on the next "
                                         "scene's picture, so clips join without a jump."},
           "reference_fidelity": {"type": "string", "enum": ["match", "max"],
                                  "description": "Single only: max = stronger likeness, "
                                                 "much slower."},
           "upscale": {"type": "string", "enum": list(service.UPSCALE),
                       "description": "Experimental 2x upscale, both modes (default off). "
                                      "The video is made at the normal size and delivered at "
                                      "twice it (portrait 960x1728), sound kept. latent: about "
                                      "2.4x the render time, sharper but can invent fine "
                                      "texture. refine: about 2.7x, adds a short second pass "
                                      "and gives the cleanest detail. Applies to the next "
                                      "render."}},
          ["project_id"]),
    _tool("add_footage", "Add the person's own videos and photos",
          "Add the person's OWN footage -- videos, photos, or a song -- to a production (made with "
          "create_project + the editor, or any storyboard project) by public URL, for a video cut "
          "from their footage with make_cut. The studio prepares and watches each file: the moments "
          "in every video, what is in them, quality and interest. Up to 20 URLs, 500 MB each here "
          "(the editor's Footage tab takes 2 GB files, uploaded in pieces).",
          _add_footage, {"project_id": {"type": "string"},
                         "urls": {"type": "array", "items": {"type": "string"}}},
          ["project_id", "urls"]),
    _tool("footage", "See the person's footage",
          "What the studio found in the person's own footage in a production: each file's status, "
          "its moments (V<n>.<k>) and photos (P<n>) with descriptions and scores, the studio's "
          "suggested length / shape / pace with the reasons, and the state of the cut.",
          _footage, {"project_id": {"type": "string"}}, ["project_id"], read_only=True),
    _tool("make_cut", "Cut the person's footage into a video",
          "Make a video from the person's own footage, every cut on the beat. kind: montage (best "
          "moments to music), product (hook, hero with the name, one shot per feature with its "
          "caption, in use, end card with name/offer/call to action), recipe (finished dish first, "
          "ingredients, steps in filming order with numbered captions, long cooking sped up) or "
          "travel (cold open, trip title, day/place cards from the files' time and GPS, talking kept "
          "with subtitles). answers: product {name, features[], offer, cta, where: social|store|"
          "marketplace}; recipe {dish, style: quick|talk, recipe}; travel {title, talk}. theme: auto or "
          "a look (natural, energetic, cinematic, nostalgic, dreamy, chill, fun, clean, adventure, "
          "fresh). music: song (their uploaded song), write (the studio writes one to fit) or none. "
          "seconds: montage 15/30/60/song/auto; recipe 30/60/90; travel 60/180/300; product follows "
          "where. REPLACES the production's shots. Ask the person first (one short round, with the "
          "suggestions from `footage`); poll `footage` for the cut, then export with render_video "
          "or send them to editor_url.",
          _make_cut, {"project_id": {"type": "string"}, "brief": {"type": "string"},
                      "kind": {"type": "string", "enum": ["montage", "product", "recipe", "travel"]},
                      "theme": {"type": "string", "enum": ["auto", "natural", "energetic", "cinematic",
                                                           "nostalgic", "dreamy", "chill", "fun", "clean",
                                                           "adventure", "fresh"]},
                      "answers": {"type": "object"},
                      "seconds": {"type": "string", "description": "15, 30, 60, song or auto"},
                      "pace": {"type": "string", "enum": ["auto", "calm", "upbeat", "energetic"]},
                      "music": {"type": "string", "enum": ["song", "write", "last", "none"]},
                      "song_id": {"type": "string"}, "mood": {"type": "string"},
                      "aspect": {"type": "string", "enum": ["9:16", "16:9", "1:1"]},
                      "keep_sound": {"type": "boolean"}}, ["project_id"]),
    _tool("footage_library", "Reuse the person's earlier footage and songs",
          "In an existing project: bring in footage, songs or clips from the person's other "
          "productions, or list them to choose from. That is footage (already watched), songs "
          "(studio-written or uploaded) and clips the studio rendered; with import_ids the chosen "
          "ones come into this production (no upload, no re-watching, no music writing). Offer "
          "it; import only what the person picks. An imported song is used with make_cut music=song song_id.",
          _footage_library, {"project_id": {"type": "string"},
                             "import_ids": {"type": "array", "items": {"type": "string"}}}, ["project_id"]),
    _tool("swap_footage", "Change one shot of a footage cut",
          "Change one shot made from the person's footage: another moment (item V<n>.<k> or P<n>; "
          "if it is already in another shot the two trade), the part used (in/out seconds), the "
          "photo's movement, framing {x 0-100, fit}, the clip's own sound, the caption on screen "
          "(empty removes it), speed (1-6, silent when sped up; never on talking) or subs_on.",
          _swap_footage, {"project_id": {"type": "string"}, "shot_id": {"type": "string"},
                          "caption": {"type": "string"}, "speed": {"type": "number"},
                          "subs_on": {"type": "boolean"},
                          "item": {"type": "string"}, "in": {"type": "number"}, "out": {"type": "number"},
                          "move": {"type": "string", "enum": ["in", "out", "left", "right", "still"]},
                          "sound": {"type": "boolean"}, "seconds": {"type": "number"},
                          "frame": {"type": "object"}}, ["project_id", "shot_id"]),
    _tool("set_cut_look", "Put a template on a footage cut",
          "Put a TEMPLATE on a finished footage cut without re-cutting -- colour, effects tied to the "
          "music (flash, zoom punch, glitch, zap, speed ramps...), transitions, text style, overlays and "
          "sound effects -- the same moments and music, re-rendered on the CPU in seconds. theme = a "
          "template id from list_templates.",
          _set_cut_look, {"project_id": {"type": "string"}, "theme": {"type": "string"},
                          "sfx": {"type": "boolean"}}, ["project_id", "theme"]),
    _tool("list_templates", "List templates for a footage cut",
          "The templates for a footage cut: built-in (velocity, glitch_drop, photo_dump, cinematic, ...), "
          "the person's own and shared ones, what each does, and which is in use.",
          _list_templates, {"project_id": {"type": "string"}}, ["project_id"], read_only=True),
    _tool("design_template", "Design new templates with the studio's AI",
          "Have the studio's thinking model design NEW templates for a cut from a vibe in the person's "
          "words, a trend they describe (style only, never a song), or a change to an existing template "
          "(base_template). They appear in the person's Templates gallery to preview and use.",
          _design_template, {"project_id": {"type": "string"}, "vibe": {"type": "string"},
                             "trend": {"type": "string"}, "base_template": {"type": "string"},
                             "count": {"type": "integer"}}, ["project_id"]),
    _tool("add_media", "Add pictures or audio by URL",
          "Add pictures (PNG/JPEG/WebP) or audio to a project from public http(s) URLs, in "
          "order. In a storyboard each picture becomes a scene; in a single clip each is a "
          "numbered reference. For a file in this chat use add_file instead.",
          _add_media,
          {**_PID, "urls": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                            "maxItems": 12}},
          ["project_id", "urls"]),
    _tool("add_file", "Add an attached or generated file",
          "Add ONE picture (PNG/JPEG/WebP), audio file (WAV/MP3/M4A) or video (MP4/MOV/WebM) "
          "to a project -- one you generated or the person attached. Pictures and audio up to "
          f"{cfg.MAX_UPLOAD_MB} MB; a video up to 95 MB goes into a storyboard project as a new "
          "scene whose look is changed as `change` says (restyle), keeping its action and "
          "sound. Pass it as "
          "`file` (or `base64` with `filename`), or pass `image_id` for a picture made with "
          "generate_image, `speech_id` for spoken audio from generate_speech, or `music_id` "
          "for a song from generate_music. "
          "Call once per "
          "file, in the order the pictures should be numbered. Use this instead of "
          "get_upload_link whenever the file lives in the chat.",
          _add_file,
          {**_PID,
           "image_id": {"type": "string",
                        "description": "A finished picture from generate_image, e.g. img_1a2b…"},
           "speech_id": {"type": "string",
                         "description": "Finished spoken audio from generate_speech, e.g. spk_1a2b… — "
                                        "added as audio (a storyboard soundtrack)."},
           "music_id": {"type": "string",
                        "description": "A finished song from generate_music, e.g. mus_1a2b… — "
                                       "added as audio (a storyboard soundtrack)."},
           "file": {"type": "object",
                    "description": "The conversation file to add.",
                    "properties": {"download_url": {"type": "string"},
                                   "file_id": {"type": "string"}},
                    "required": ["download_url", "file_id"]},
           "base64": {"type": "string",
                      "description": "Alternative to `file`: the file's bytes, base64 "
                                     "encoded. Only practical for small files."},
           "filename": {"type": "string",
                        "description": "Optional name; its extension decides picture, audio or "
                                       "video (.mp4/.mov/.webm); without one the bytes decide."},
           "change": {"type": "string",
                      "description": "Video only: what to change in it, e.g. \"a hand-drawn "
                                     "cartoon\" or \"it is snowing\". Its action and sound are "
                                     "kept; up to the first 14 s are restyled."}},
          ["project_id"], meta={"openai/fileParams": ["file"]}),
    _tool("get_upload_link", "Get an upload link",
          "A one-hour link that accepts picture and audio files (not video) for one project by HTTP POST, "
          "with a ready curl command — for files on a disk you can reach with a shell. For a "
          "file in this conversation (generated or attached), use add_file instead.",
          _get_upload_link, _PID, ["project_id"], read_only=True),
    _tool("plan_scenes", "Plan scenes from the story",
          "In an existing project: split its story into one scene prompt per picture, "
          "REPLACING the current scenes (storyboard projects only). Skip this if you would rather write the prompts "
          "yourself with set_scenes.",
          _plan_scenes, _PID, ["project_id"], destructive=True),
    _tool("set_scenes", "Write scene prompts",
          "In an existing project: set the prompt, title, length or use_case of scenes by number "
          "(storyboard projects only; scene 1 is the first picture). Only the scenes listed change. A prompt should say "
          "what moves and how the camera moves — not describe the still picture. use_case "
          "picks the model: animate (default), perform, longtalk, talk2, motion, recast, "
          "restyle; then give the scene its video (set_scene_video) or voices "
          "(set_scene_voice) when that use case needs them.",
          _set_scenes,
          {**_PID,
           "scenes": {"type": "array", "minItems": 1, "items": {
               "type": "object",
               "properties": {"scene": {"type": "integer", "minimum": 1},
                              "prompt": {"type": "string"}, "title": {"type": "string"},
                              "seconds": {"type": "integer", "minimum": 1, "maximum": 60,
                                          "description": "Scene length: up to 11 s for animate, "
                                                         "15 s motion/perform, 14 s recast/"
                                                         "restyle, 60 s talk (follows the voices)."},
                              "use_case": {"type": "string", "enum": ["animate", "perform",
                                           "longtalk", "talk2", "motion", "recast", "restyle"],
                                           "description": "What happens in this scene; each "
                                           "is made by the model built for it (get_guide "
                                           "topic use_cases)."},
                              "characters": {"type": "array", "items": {"type": "string"},
                                             "description": "the characters/places/objects in this "
                                                            "scene, by name (set_characters)"},
                              "wear": {"type": "object", "description": "what a character wears/"
                                       "carries in THIS scene when it differs from their usual: "
                                       "{\"Abhi\": [\"Abhi's kurta\"]}; null goes back to usual"},
                              "opts": {"type": "object", "description": "layout (talk2), who "
                                       "(recast: who is replaced), change (restyle)",
                                       "properties": {"layout": {"type": "string", "enum": [
                                           "left_right", "right_left"]}, "who": {"type": "string"},
                                           "change": {"type": "string"}},
                                       "additionalProperties": False}},
               "required": ["scene"]}}},
          ["project_id", "scenes"]),
    _tool("set_scene_video", "Give a scene its video",
          "In an existing project: give a scene the video it works from (storyboard projects only), for use_case motion (copy its "
          "movements), recast (replace a person in it), restyle (change its look) or perform "
          "(a loose motion/camera guide). Either another scene's rendered clip (from_scene) "
          "or a public video URL (video_url, up to 95 MB).",
          _set_scene_video,
          {**_PID, "scene": {"type": "integer", "minimum": 1},
           "from_scene": {"type": "integer", "minimum": 1},
           "video_url": {"type": "string"}},
          ["project_id", "scene"]),
    _tool("set_scene_voice", "Give a scene its voice or song",
          "In an existing project: give a scene its voice or song (storyboard projects only), for use_case longtalk (one voice or song, up to 60 s) or talk2 "
          "(speaker 1, then speaker 2). From a finished generate_speech result (speech_id), a "
          "generate_music result (music_id) or a public audio URL. The scene's length follows "
          "the voices.",
          _set_scene_voice,
          {**_PID, "scene": {"type": "integer", "minimum": 1},
           "speaker": {"type": "integer", "enum": [1, 2], "description": "talk2: 1 or 2"},
           "speech_id": {"type": "string"}, "music_id": {"type": "string"},
           "audio_url": {"type": "string"}},
          ["project_id", "scene"]),
    _tool("render_video", "Generate or regenerate the video",
          "Makes the project's video: queues it and returns at once (poll get_status); uses "
          "the studio's GPU and counts toward the hourly render limit. A single clip with no "
          "picture gets one first: the studio draws the starting picture from the story "
          "(about 20 s), so a video from words is create_project + render_video. "
          "It replaces the project's previous video. "
          "Storyboard: renders every scene and joins them, or pass `scenes` to regenerate "
          "only those and keep the other clips. Single: renders the one clip.",
          _render_video,
          {**_PID, "scenes": {"type": "array", "items": {"type": "integer", "minimum": 1},
                              "description": "Storyboard only: scene numbers to regenerate. "
                                             "Omit to regenerate the whole video."}},
          ["project_id"]),
    _tool("make_video", "Make a video",
          "Makes a short video in one call from words, a picture or the person's own video "
          "(restyled). It uses the studio's GPU (counts toward the hourly render limit) and "
          "returns at once with project_id; poll get_status. A picture comes as `file`, `base64` "
          "or `image_id`; a video file is restyled with `prompt` as the new look. For films with scenes, "
          "characters and lines use create_project and the scene tools instead.",
          _make_video,
          {"prompt": {"type": "string",
                      "description": "Words or picture: what is seen, what moves, how the camera "
                                     "moves and what is heard, one paragraph (a picture with just "
                                     "\"animate this\" is fine: the studio adds gentle, natural "
                                     "movement). Video file only: the new look, e.g. a hand-drawn "
                                     "cartoon."},
           "file": {"type": "object",
                    "description": "The person's picture (PNG/JPEG/WebP, up to 16 MB) or video "
                                   "(MP4/MOV/WebM, up to 95 MB) as a conversation file.",
                    "properties": {"download_url": {"type": "string"},
                                   "file_id": {"type": "string"}},
                    "required": ["download_url", "file_id"]},
           "base64": {"type": "string",
                      "description": "Alternative to `file`: the picture's or video's bytes."},
           "filename": {"type": "string",
                        "description": "The file's name; its extension decides picture or video "
                                       "(.mp4/.mov/.webm = video); without one the bytes decide."},
           "image_id": {"type": "string",
                        "description": "A picture made with generate_image, as the first frame."},
           "orientation": {"type": "string", "enum": ["portrait", "landscape", "square"],
                           "description": "portrait = 9:16 (phones), landscape = 16:9, "
                                          "square = 1:1. Default portrait."},
           "seconds": {"type": "integer", "minimum": 3, "maximum": 15,
                       "description": "Length from words or a picture (default 10). A restyled "
                                      "video keeps its own length, up to 14 s."},
           "title": {"type": "string", "description": "Optional; the prompt's start by default."}},
          ["prompt"], meta={"openai/fileParams": ["file"]}),
    _tool("get_status", "Check a render",
          "Render progress for a project, per scene, and the video download link once it has "
          "succeeded.",
          _get_status, _PID, ["project_id"], read_only=True),
    _tool("cancel_render", "Cancel a render",
          "Stops a project's queued or running render and frees the GPU; the previous video, if any, is kept.",
          _cancel_render, _PID, ["project_id"]),
    _tool("generate_image", "Generate a picture",
          "Makes a picture from words, or changes the person's photo (a cartoon, a new "
          "background), on the studio's GPU. With only a prompt it is text-to-image. "
          "With source pictures it is image-to-image: the prompt says what to change, or how "
          "to combine them (\"the person in picture 1 standing in the room from picture 2\"). "
          "Up to 4 sources, from any mix of `file`, `base64`, `image_ids`, project "
          "`pictures` and `urls` — numbered in THAT order, which is what \"picture 1\" in "
          "the prompt refers to. An edit with no size given comes back at the first "
          "source's size. `model`: leave it out -- minimax-h3-image (the default) does text-to-image, "
          "edits and pictures from references (refer to them as <Picture 1>, <Picture 2>...), "
          "keeping a person's identity. nemotron-image composes crowded, many-subject scenes best "
          "but takes no source pictures. Use a qwen-image model ONLY when the person explicitly "
          "asks for Qwen. "
          "Usually returns the finished picture within the call; if `status` is not "
          "`succeeded`, call get_image. Counts against the account's hourly image limit.",
          _generate_image,
          {"prompt": {"type": "string",
                      "description": "What to draw, or for image-to-image, what to change."},
           "model": {"type": "string", "enum": list(images.MODELS),
                     "description": "; ".join(f"{k}: {v}" for k, v in images.MODELS.items())},
           "orientation": {"type": "string", "enum": list(images.SIZES),
                           "description": "square 1024x1024, portrait 864x1536, landscape "
                                          "1536x864. For a storyboard scene, match the "
                                          "project's orientation."},
           "width": {"type": "integer", "minimum": images.MIN_SIDE,
                     "maximum": images.MAX_SIDE,
                     "description": "Exact size instead of orientation; give height too."},
           "height": {"type": "integer", "minimum": images.MIN_SIDE,
                      "maximum": images.MAX_SIDE},
           "seed": {"type": "integer", "minimum": 0,
                    "description": "Repeat a result exactly with the same prompt and seed."},
           "file": {"type": "object",
                    "description": "Image-to-image: a picture in this conversation.",
                    "properties": {"download_url": {"type": "string"},
                                   "file_id": {"type": "string"}},
                    "required": ["download_url", "file_id"]},
           "base64": {"type": "string",
                      "description": "Image-to-image: a picture's bytes, base64 encoded."},
           "image_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 4,
                         "description": "Image-to-image: earlier results from "
                                        "generate_image — pass the last one to refine it."},
           "urls": {"type": "array", "items": {"type": "string"}, "maxItems": 4,
                    "description": "Image-to-image: public http(s) links to pictures."},
           "project_id": {"type": "string",
                          "description": "Only with `pictures`: the project they are in."},
           "pictures": {"type": "array", "items": {"type": "integer", "minimum": 1},
                        "maxItems": 4,
                        "description": "Image-to-image: picture numbers in project_id."}},
          ["prompt"], meta={"openai/fileParams": ["file"]}),
    _tool("get_image", "Check a picture",
          "Status of a picture from generate_image; once it has succeeded, the picture "
          "itself and a download link.",
          _get_image,
          {"image_id": {"type": "string", "description": "e.g. img_1a2b…"}},
          ["image_id"], read_only=True),
    _tool("generate_speech", "Speak text aloud",
          "Turn text into speech with Qwen3-TTS on the studio's GPU. By default a preset "
          "`speaker` reads it (Ryan if none given), optionally steered with `instruct`. To "
          "speak in someone else's voice instead, pass ONE reference audio clip (`file`, "
          "`reference_base64` or `reference_url`, 5-30 s of clear speech). BURMESE: text in Burmese "
          "script (or language=Burmese) is spoken by a separate engine, VoxCPM2, with its own "
          "speakers Thiri (default), Nandar, Kyaw and U_Ba; the other speakers cannot speak "
          "Burmese and these four speak only Burmese. A clone can speak Burmese whatever "
          "language the clip is in; for Burmese the clone uses the audio only, so "
          "reference_text, match and temperature have no effect. HINDI: text in Devanagari "
          "(or language=Hindi): native VoxCPM2 speakers Meera (default), Anaya, Arjun, Vikram "
          "(Hindi only), or any Qwen speaker with a foreign accent; Hindi clones run on VoxCPM2. SANSKRIT ŚLOKA CHANT: "
          "language=Sanskrit (or speaker=Vagdhenu) CHANTS the text as a traditional "
          "recitation with Vāgdhenu, a metre-aware model with one voice. It is never "
          "auto-detected, because Hindi and Sanskrit share Devanagari. Pass the verse in any "
          "Indian script or IAST; several ślokas (each ending in ॥) are chanted one by one and "
          "joined. The metre is detected unless `meter` is given; the result's message names "
          "the metre used; no cloning or `instruct`. By default "
          "(match=style) the clone copies the speaker's accent, pace and delivery: that needs "
          "the clip's exact words, which are transcribed automatically if `reference_text` is "
          "not given (pass it when you know it — accuracy matters). match=timbre copies only "
          "the voice colour. `takes` (1-3) makes variations to choose from; `seed` repeats "
          "one. Up to 1200 characters per clip — split longer text. "
          "Usually finishes within the call; otherwise poll get_speech (it may wait in a queue "
          "behind pictures/videos; the reply gives its position).",
          _generate_speech,
          {"text": {"type": "string", "maxLength": speech.MAX_TEXT,
                    "description": "The words to speak."},
           "speaker": {"type": "string", "enum": list(speech.SPEAKERS),
                       "description": "Preset voice. " + "; ".join(
                           f"{k} ({v})" for k, v in speech.SPEAKERS.items()) +
                       ". The first nine (Qwen) speak every language except Burmese, Hindi with "
                       "a foreign accent; Thiri, Nandar, Kyaw and U_Ba speak only Burmese; "
                       "Meera, Anaya, Arjun and Vikram speak only Hindi, natively; Vagdhenu "
                       "chants Sanskrit ślokas only."},
           "meter": {"type": "string", "enum": speech.METERS,
                     "description": "Sanskrit chant only: the chandas to chant in. auto "
                                    "(default) detects it from the verse; anuṣṭubh is the "
                                    "common śloka metre (e.g. the Gītā)."},
           "language": {"type": "string", "enum": speech.LANGUAGES,
                        "description": "Language of the text; Auto detects it (Burmese "
                                       "script goes to the Burmese voices; Devanagari is Hindi, "
                                       "spoken by Meera unless a speaker is given)."},
           "instruct": {"type": "string", "maxLength": speech.MAX_INSTRUCT,
                        "description": "Preset speakers only: how to say it, e.g. \"warm and "
                                       "slow, like a bedtime story\" or \"angry, shouting\"."},
           "file": {"type": "object",
                    "description": "Voice clone: an audio clip in this conversation.",
                    "properties": {"download_url": {"type": "string"},
                                   "file_id": {"type": "string"}},
                    "required": ["download_url", "file_id"]},
           "reference_base64": {"type": "string",
                                "description": "Voice clone: an audio clip's bytes, base64."},
           "reference_url": {"type": "string",
                             "description": "Voice clone: a public http(s) link to an audio clip."},
           "reference_text": {"type": "string",
                              "description": "Voice clone: the exact words spoken in the "
                                             "reference clip. Transcribed automatically "
                                             "when omitted."},
           "match": {"type": "string", "enum": list(speech.MATCHES),
                     "description": "Voice clone: style (default) = accent, pace and delivery "
                                    "too; timbre = voice colour only."},
           "temperature": {"type": "number", "minimum": 0.1, "maximum": 1.5,
                           "description": "Expressiveness / variation. Clones default to "
                                          "0.7; lower is flatter, higher is livelier."},
           "seed": {"type": "integer", "minimum": 0,
                    "description": "Repeat a take exactly (same text, voice and settings)."},
           "takes": {"type": "integer", "minimum": 1, "maximum": speech.MAX_TAKES,
                     "description": "How many variations to make (each counts toward the "
                                    "hourly limit)."}},
          ["text"], meta={"openai/fileParams": ["file"]}),
    _tool("get_speech", "Check spoken audio",
          "Status of spoken audio from generate_speech (sound only, no video), and its audio "
          "link once it has succeeded.",
          _get_speech,
          {"speech_id": {"type": "string", "description": "e.g. spk_1a2b…"}},
          ["speech_id"], read_only=True),
    _tool("list_speech", "List spoken audio",
          "The signed-in person's 30 most recent audio clips from generate_speech, newest first, "
          "with their text and audio links.",
          _list_speech, read_only=True),
    _tool("generate_music", "Make a song",
          "Make a song or music on the studio's GPU (ACE-Step 1.5 by default). `task` picks what to do:\n"
          "- describe: one sentence in `description`; the studio writes family-safe lyrics "
          "about it in the song's language and checks them before singing, plus the style.\n"
          "- custom (default): your `lyrics` — use [Verse], [Chorus], [Bridge], [Intro], "
          "[Outro] tags on their own lines — plus a `style` (genre, instruments, mood, vocal "
          "type, tempo: \"female vocal, acoustic folk, fingerpicked guitar, warm, 90 bpm\"). "
          "Set instrumental=true for no vocals. A reference_* track steers the sound.\n"
          "- cover: re-perform source_* in a new `style` (required) — the original words "
          "are kept unless you give new `lyrics`; `strength` 0-1 = how closely to follow "
          "the source (default 0.5; 0.3 = big genre change, 0.8 = subtle).\n"
          "- repaint: regenerate seconds `start`..`end` (3-90 s) of source_*; the rest is "
          "kept. `style`/`lyrics` default to the source song's.\n"
          "- extract: pull one stem (`track`) out of source_*.\n"
          "- add_layer: generate a new stem (`track`) that fits source_*; `style` "
          "describes only that new part (required).\n"
          "- extend: make source_* longer by `add_seconds` (10-120, default 30); optional "
          "`lyrics` are sung in the new part.\n"
          "- accompany: build `instruments` around a single track (e.g. a band under an "
          "a-cappella vocal); `style` describes the arrangement (required).\n"
          "- my_voice: the person SINGS in source_* (no music needed, 8 s to 5 min); their own "
          "voice is cleaned and gently tuned (`tuning`), never replaced, and a whole band is "
          "played round it, three takes to choose from. `band_style` auto, indian or filmi; "
          "`band` and `style` (mood, instruments wanted or not wanted) are requests; give `bpm` only "
          "if they sang to a known beat. Takes 2-4 "
          "minutes; get_music returns every take's link.\n"
          "For an uploaded source with no `lyrics`, the words are transcribed from it.\n"
          "`model`: ace-step (default) or flash = ACE Music V1 Flash, faster and strong on "
          "English songs and instrumentals; new songs (describe/custom) only, and it cannot sing "
          "Hindi -- Hindi, languages Flash lacks, a reference_* track and every edit task are "
          "made with ACE-Step (the result's model_used and model_note say so). Flash's engine "
          "starts for the job, so a Flash song takes up to a minute longer to begin.\n"
          "Usually 20-90 s once it starts. While the GPU is busy with pictures or videos it "
          "waits in a queue; the reply gives queue_position — then poll get_music every ~20 s. "
          "Give the person the audio_url. Counts against the account's hourly music limit.",
          _generate_music,
          {"task": {"type": "string", "enum": list(music.TASKS)},
           "model": {"type": "string", "enum": list(music.MODELS),
                     "description": "ace-step (default) or flash (optional: faster; English and "
                                    "instrumental new songs; not Hindi)."},
           "description": {"type": "string", "maxLength": music.MAX_PROMPT,
                           "description": "describe: what the song should be, e.g. \"an "
                                          "upbeat Hindi wedding song about the monsoon\"."},
           "lyrics": {"type": "string", "maxLength": music.MAX_LYRICS,
                      "description": "The words to sing, with [Verse]/[Chorus] section tags."},
           "style": {"type": "string", "maxLength": music.MAX_PROMPT,
                     "description": "Genre, instruments, mood, vocal type, tempo."},
           "instrumental": {"type": "boolean", "description": "No vocals."},
           "language": {"type": "string", "enum": list(music.LANGUAGES),
                        "description": "Language the lyrics are sung in (code). unknown = auto."},
           "duration": {"type": "number", "minimum": music.MIN_S, "maximum": music.MAX_S,
                        "description": "Length in seconds; omit to let the model choose."},
           "bpm": {"type": "integer", "minimum": 30, "maximum": 300},
           "key": {"type": "string", "description": "e.g. \"C major\", \"A minor\"."},
           "time_signature": {"type": "string", "enum": ["2", "3", "4", "6"],
                              "description": "Beats per bar: 2, 3, 4, or 6 (6/8)."},
           "seed": {"type": "integer", "minimum": 0,
                    "description": "Repeat a result with the same inputs and seed."},
           "strength": {"type": "number", "minimum": 0, "maximum": 1,
                        "description": "cover: how closely to follow the source (default 0.5)."},
           "start": {"type": "number", "minimum": 0, "description": "repaint: from (s)."},
           "end": {"type": "number", "minimum": 0, "description": "repaint: to (s)."},
           "add_seconds": {"type": "number", "minimum": music.MIN_ADD_S,
                           "maximum": music.MAX_ADD_S,
                           "description": "extend: how many seconds to add (default 30)."},
           "track": {"type": "string", "enum": music.TRACKS + [music.INSTRUMENTAL],
                     "description": "extract / add_layer: which stem. vocals = only the voices; "
                                    "instrumental (extract only) = everything but the voices: "
                                    "the song without its singer, karaoke; drums, bass, guitar "
                                    "... = only that instrument."},
           "instruments": {"type": "array", "items": {"type": "string", "enum": music.TRACKS},
                           "description": "accompany: instruments to build around the track."},
           "band": {"type": "array", "maxItems": MAX_PICKED,
                    "items": {"type": "string", "enum": list(INSTRUMENTS)},
                    "description": "my_voice: instruments to ask the band for; omit for auto."},
           "band_style": {"type": "string", "enum": list(band.STYLES),
                          "description": "my_voice: auto (default), indian = harmonium, tabla, "
                                         "bansuri; filmi = piano, guitar, strings, bansuri."},
           "tuning": {"type": "string", "enum": list(sing.TUNING),
                      "description": "my_voice: how much to correct the pitch (default natural)."},
           "title": {"type": "string", "description": "Optional name for the song."},
           "source_music_id": {"type": "string", "description": "source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: an earlier song from generate_music."},
           "source_speech_id": {"type": "string", "description": "source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: a clip from generate_speech."},
           "source_file": {"type": "object", "description": "source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: an audio file in this conversation.",
                    "properties": {"download_url": {"type": "string"}, "file_id": {"type": "string"}},
                    "required": ["download_url", "file_id"]},
           "source_base64": {"type": "string", "description": "source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: audio bytes, base64."},
           "source_url": {"type": "string", "description": "source track for cover/repaint/extract/add_layer/extend/accompany/my_voice: a public http(s) link to audio."},
           "reference_music_id": {"type": "string", "description": "Style reference (custom/describe): an earlier song from generate_music."},
           "reference_speech_id": {"type": "string", "description": "Style reference (custom/describe): a clip from generate_speech."},
           "reference_file": {"type": "object", "description": "Style reference (custom/describe): an audio file in this conversation.",
                    "properties": {"download_url": {"type": "string"}, "file_id": {"type": "string"}},
                    "required": ["download_url", "file_id"]},
           "reference_base64": {"type": "string", "description": "Style reference (custom/describe): audio bytes, base64."},
           "reference_url": {"type": "string", "description": "Style reference (custom/describe): a public http(s) link to audio."},
          },
          [], meta={"openai/fileParams": ["source_file", "reference_file"]}),
    _tool("get_music", "Check a song",
          "Status of a song from generate_music — queue position while waiting; once it has "
          "succeeded, the audio link, the final lyrics and the bpm/key it was made in.",
          _get_music,
          {"music_id": {"type": "string", "description": "e.g. mus_1a2b…"}},
          ["music_id"], read_only=True),
    _tool("list_music", "List songs",
          "The signed-in person's 30 most recent songs from generate_music, newest first.",
          _list_music, read_only=True),
    _tool("list_images", "List pictures",
          "Lists the pictures the person has made with generate_image: the 30 most recent, "
          "newest first, with prompts and download links.",
          _list_images, read_only=True),
    _tool("list_voices", "List my voices",
          "The person's own trained voices (made from their own recordings), with status, how "
          "much audio they have, and the measured voice profile (range, vibrato, tone). Voices "
          "are private to their owner and are kept until deleted.",
          _list_voices, read_only=True),
    _tool("get_voice", "Get a voice", "One voice: status, training progress, profile.",
          _get_voice, {"voice_id": {"type": "string"}}, ["voice_id"], read_only=True),
    _tool("get_voice_upload_link", "Link to add recordings",
          "A page where the PERSON creates a voice and uploads or records their own voice in "
          "their browser. Give them the URL. Never upload someone's voice for them.",
          _voice_upload_link, {"voice_id": {"type": "string",
                                            "description": "omit to create a new voice"}},
          read_only=True),
    _tool("train_voice", "Train a voice",
          "Start training once the person has uploaded at least 5 minutes of singing (10-30 "
          "sounds fuller). Runs in slices on the shared GPU (20-40 min). Poll get_voice.",
          _train_voice, {"voice_id": {"type": "string"},
                         "quality": {"type": "string", "enum": ["standard", "high"]}},
          ["voice_id"]),
    _tool("resing_song", "Change the singer to my voice",
          "Re-sing a song's lead vocal in the person's trained voice and mix it back onto the "
          "original music. key=auto moves the vocal by octaves into their range. It keeps the "
          "original melody and phrasing. Give the song as one source_*.",
          _resing_song, {"voice_id": {"type": "string"},
                         "key": {"type": "string", "description": "auto, or semitones -24..24"},
                         "keep_backing_vocals": {"type": "boolean"},
                         "source_music_id": {"type": "string", "description": "a song from generate_music"},
                         "source_file": {"type": "object", "properties": {"download_url": {"type": "string"},
                                         "file_id": {"type": "string"}}, "required": ["download_url", "file_id"]},
                         "source_url": {"type": "string", "description": "public http(s) audio link"},
                         "source_base64": {"type": "string"}},
          ["voice_id"]),
    _tool("sing_song", "Sing a new song in my voice",
          "Sings a song in the person's own trained voice, from a `description` or `lyrics` + "
          "optional `style`. Needs a voice they have trained; for any other song use "
          "generate_music. It is performed in their range and manner from their voice profile. "
          "About 1-2 minutes when the GPU is free.",
          _sing_song, {"voice_id": {"type": "string"},
                       "description": {"type": "string", "maxLength": 1000},
                       "lyrics": {"type": "string", "maxLength": 4000},
                       "style": {"type": "string", "maxLength": 1000},
                       "language": {"type": "string"},
                       "duration_s": {"type": "number", "minimum": 10, "maximum": 360},
                       "seed": {"type": "integer", "minimum": 0},
                       "use_style_model": {"type": "boolean", "description": "perform it with the person's trained singing style when they have one (default true)"},
                       "style_strength": {"type": "number", "minimum": 0, "maximum": 1, "description": "how strongly (default 0.8)"}},
          ["voice_id"]),
    _tool("speak_as_voice", "Speak text in my voice",
          "Say text in the person's trained voice. Burmese (Myanmar) and Hindi text work too: "
          "they are detected automatically (or pass language=Burmese / language=Hindi) and "
          "spoken by the VoxCPM2 engine before the person's timbre is applied.",
          _speak_as_voice, {"voice_id": {"type": "string"},
                            "text": {"type": "string", "maxLength": 2000},
                            "language": {"type": "string"},
                            "delivery": {"type": "string", "description": "e.g. calm and slow"}},
          ["voice_id", "text"]),
    _tool("my_library", "My library",
          "The person's Library of characters, places, props, styles and voices, kept for every "
          "project (then those in their other productions): name, kind, description, picture. "
          "Use one in a project with set_characters (same name) or add it by from_ref_id.",
          _my_library, {"query": {"type": "string"}}, read_only=True),
    _tool("list_characters", "List characters",
          "Lists an existing project's characters, places, props (outfits, objects) and styles (storyboard projects only): "
          "description, picture (picture_url), what goes with them, their voice, and whether the "
          "person has chosen the look.",
          _list_characters, _PID, ["project_id"], read_only=True),
    _tool("set_characters", "Add or change characters",
          "In an existing project: add or change characters, places, props and styles by name (storyboard projects only). Give each "
          "character the story's own description (age, skin, hair, clothes), a `voice` brief "
          "(gender, age, pitch, timbre, pace, accent) -- their own voice is designed from it -- "
          "and `goes_with`: the props (outfit, objects) and style that always come with them. A "
          "picture the person gives (image_id or picture_url) is their look; a character sheet "
          "(several views side by side) is cut into views automatically.",
          _set_characters,
          {**_PID, "characters": {"type": "array", "items": {"type": "object", "properties": {
              "name": {"type": "string"},
              "kind": {"type": "string", "enum": ["character", "location", "prop", "style", "voice"]},
              "description": {"type": "string"}, "voice": {"type": "string"},
              "goes_with": {"type": "array", "items": {"type": "string"}},
              "image_id": {"type": "string"}, "picture_url": {"type": "string"},
              "speaker": {"type": "string", "description": "a preset voice instead of a designed one"},
              "rename": {"type": "string"}},
              "required": ["name"], "additionalProperties": False}},
           "remove": {"type": "array", "items": {"type": "string"}}},
          ["project_id"]),
    _tool("draw_characters", "Draw characters",
          "In an existing project: draw pictures for the characters, places, props and styles that have none "
          "(or `names`, or `again` to redraw; storyboard projects only). Then show them to the person and ask them to "
          "choose: nothing else is made with a character until choose_looks.",
          _draw_characters,
          {**_PID, "names": {"type": "array", "items": {"type": "string"}},
           "again": {"type": "boolean"}, "prompt": {"type": "string"}, "model": {"type": "string"}},
          ["project_id"]),
    _tool("choose_looks", "Choose characters' looks",
          "In an existing project: record that the person has chosen these characters' looks (omit `characters` for all "
          "of them). Call it ONLY after showing the person the pictures and hearing their choice. "
          "Until then no scene picture, voice or video is made with a character.",
          _choose_looks,
          {**_PID, "characters": {"type": "array", "items": {"type": "string"}},
           "person_chose": {"type": "boolean",
                            "description": "true = the person saw the pictures and chose. "
                                           "Never set it on your own judgement."}},
          ["project_id", "person_chose"]),
    _tool("design_voice", "Design a character's voice",
          "In an existing project: design (or redesign) a character's own voice from a voice brief (or their "
          "description). expressive=true keeps the same voice but makes it livelier (a new "
          "sample in their own attitude) -- use it when their lines sound flat or robotic. "
          "Their lines are voiced again in it.",
          _design_voice,
          {**_PID, "character": {"type": "string"}, "voice": {"type": "string"},
           "expressive": {"type": "boolean"}},
          ["project_id", "character"]),
    _tool("edit_picture", "Edit a picture",
          "Change something in a scene's picture (scene) or a character's picture (character) "
          "and keep everything else: say only what changes ('she is not smiling', 'evening "
          "light'). Returns options; use_picture puts the chosen one in place.",
          _edit_picture,
          {**_PID, "scene": {"type": "integer", "minimum": 1}, "character": {"type": "string"},
           "instruction": {"type": "string"}, "count": {"type": "integer", "minimum": 1, "maximum": 3},
           "model": {"type": "string"}},
          ["project_id", "instruction"]),
    _tool("use_picture", "Use a picture",
          "Put a picture in as a scene's picture (it becomes that scene's first frame) or a "
          "character's picture (that also chooses the character's look). PREFERRED: draw scene "
          "pictures with YOUR OWN image tool and pass them here as `file` (or base64 / "
          "picture_url); the studio turns them into video. No image tool? Use a studio picture "
          "(generate_image, edit_picture) as image_id, or draw_scene_pictures.",
          _use_picture,
          {**_PID, "image_id": {"type": "string"}, "file": {"type": "object", "description": "A picture in this conversation (one you generated or the person attached).",
                    "properties": {"download_url": {"type": "string"}, "file_id": {"type": "string"}},
                    "required": ["download_url", "file_id"]},
           "base64": {"type": "string"}, "picture_url": {"type": "string"},
           "scene": {"type": "integer", "minimum": 1}, "character": {"type": "string"}},
          ["project_id"], meta={"openai/fileParams": ["file"]}),
    _tool("add_character_sheet", "Add a character or place from one picture",
          "In an existing project: make a character or place from ONE reference-sheet picture (the best way). Draw the sheet with your own "
          "image tool, or with generate_image if you have none (a turnaround on a plain background: front, three-quarter, side, back and "
          "a face close-up; for a place: the main view plus wide / reverse / detail / aerial "
          "views) and pass it here. The studio's own model cuts it into views, says which is "
          "which, writes the description and (for a character) a voice brief, and makes the "
          "asset every scene draws from. One plain picture also works: the studio then draws "
          "the other views itself. Same name again = replace that look. person_chose=true only "
          "if the person approved this look; else show them and call choose_looks after.",
          _add_character_sheet,
          {**_PID, "file": {"type": "object", "description": "A picture in this conversation (one you generated or the person attached).",
                    "properties": {"download_url": {"type": "string"}, "file_id": {"type": "string"}},
                    "required": ["download_url", "file_id"]},
           "base64": {"type": "string", "description": "Alternative: the picture's bytes, base64."},
           "picture_url": {"type": "string", "description": "Alternative: a public picture URL."},
           "image_id": {"type": "string", "description": "Alternative: a studio picture."},
           "name": {"type": "string", "description": "The character's or place's name."},
           "kind": {"type": "string", "enum": ["character", "location", "prop"],
                    "description": "Leave out to let the studio decide from the picture."},
           "description": {"type": "string", "description": "Optional: what the story says about them."},
           "voice": {"type": "string", "description": "Optional voice brief (characters), e.g. "
                     "\"warm older woman, slow, Burmese\"."},
           "person_chose": {"type": "boolean"}},
          ["project_id"], meta={"openai/fileParams": ["file"]}),
    _tool("review_scenes", "Review the scene pictures",
          "Shows an existing project's scene pictures as ONE contact sheet (a single image) plus the studio's own judge "
          "verdict per scene (score, problems, suggested fix) and a continuity check of the whole "
          "sequence against the character sheets. Look at it and critique: does each scene show "
          "the story moment, with the right characters in their approved looks and the film's "
          "style? Then send ALL fixes in one revise_scenes call. Pictures without a verdict are "
          "judged in the background (call again in a few minutes). Cheap: use it instead of "
          "get_image on each scene.",
          _review_scenes,
          {**_PID, "sheet": {"type": "boolean", "description": "include the contact sheet (default true)"}},
          ["project_id"], read_only=True),
    _tool("revise_scenes", "Fix scene pictures from notes",
          "Fix many scenes in ONE call: [{scene, note, redraw?}]. Each note is a plain instruction "
          "for that scene's picture (\"the turtle bites the middle of the stick; the geese hold the "
          "ends in their beaks\"). The studio edits the picture (or draws it again when "
          "redraw=true -- for a wrong composition), judges the new one against the current one and "
          "keeps the better. Runs in the background, one scene at a time (~30-60 s each); then "
          "call review_scenes.",
          _revise_scenes,
          {**_PID, "notes": {"type": "array", "minItems": 1, "maxItems": 30, "items": {
              "type": "object", "required": ["scene", "note"],
              "properties": {"scene": {"type": "integer", "minimum": 1},
                             "note": {"type": "string", "maxLength": 600},
                             "redraw": {"type": "boolean"}}}}},
          ["project_id", "notes"]),
    _tool("set_lines", "Add spoken lines",
          "What is SAID in an editor production: dialogue and narration under scenes, each line "
          "voiced automatically in its speaker's own voice (designed from the character's voice "
          "brief, a preset, or a cloned sample). speaker = a character's name, or a narrator "
          "added with set_characters(kind=voice); leave it out for an unassigned line. Lip-sync "
          "(longtalk/talk2) scenes speak the lines under them; other scenes play them over the "
          "picture. delivery = how to say it (\"whispering, scared\").",
          _set_lines,
          {**_PID, "lines": {"type": "array", "minItems": 1, "maxItems": 200, "items": {
              "type": "object", "required": ["scene", "text"],
              "properties": {"scene": {"type": "integer", "minimum": 1},
                             "speaker": {"type": "string"},
                             "text": {"type": "string", "maxLength": 1200},
                             "delivery": {"type": "string"}}}}},
          ["project_id", "lines"]),
    _tool("draw_scene_pictures", "Draw scene pictures",
          "In an existing project: draw each scene's picture (or `scenes`; storyboard projects only) from its characters, their "
          "outfits and its place, keeping each character the same person; scenes of one camera "
          "set-up are made from its first picture, and a reviewer checks faces, text and the room "
          "and fixes or redraws by itself. redraw=true draws pictures again (e.g. when characters "
          "look different from scene to scene). Runs in the background; get_status shows "
          "progress. No video is made.",
          _draw_scene_pictures,
          {**_PID, "scenes": {"type": "array", "items": {"type": "integer"}},
           "redraw": {"type": "boolean"}}, ["project_id"]),
    _tool("share_to_batiyao", "Share to Batiyao",
          "Posts a finished item to the person's Batiyao (a post COSTS them 1.0 BuckBuck; a story is free): kind project (its film), image, speech "
          "or music. mode post (text up to 500 characters, no #hashtags; COSTS the person 1.0 "
          "BuckBuck -- confirm_spend only after they agreed) or story (free; a picture or a video "
          "up to 30 s; safe for everyone).",
          _share_to_batiyao,
          {"kind": {"type": "string", "enum": ["project", "image", "speech", "music"]},
           "id": {"type": "string"}, "mode": {"type": "string", "enum": ["post", "story"]},
           "text": {"type": "string"}, "rating": {"type": "string", "enum": ["sfw", "suggestive", "nsfw"]},
           "confirm_spend": {"type": "boolean"}},
          ["kind", "id", "mode"]),
    _tool("make_podcast", "Make a podcast",
          "Make a two-host DEBATE PODCAST about a topic, end to end: research agents read the web "
          "for each side, fact-checkers check every claim against fresh sources, a neutral "
          "orchestrator keeps the points where the hosts really collide, and the script is written "
          "segment by segment. It lands in the studio's editor as a new production: the two hosts "
          "as characters (the person chooses their looks; voices designed from the description), "
          "a scene per segment, and InfiniteTalk talking shots with every line under them. Takes "
          "~10-25 minutes; returns podcast_id at once. Use it whenever the person asks for a "
          "podcast, debate, discussion show or two-person conversation episode. FIT THE SIDES TO "
          "THE TOPIC with hosts[].lens: a comparison (X vs Y) gets one host arguing for X and one "
          "for Y; a yes/no question one for and one against; left vs right (the default, hosts "
          "Elena Vance and Marcus Sterling) only for political policy questions. Give each host a "
          "name, look and voice that suit their side (e.g. an Indian host arguing for India). "
          "Leave hosts out and the podcast's own research planner draws two fitting sides and "
          "hosts from the topic. When the person names their OWN characters as hosts (e.g. "
          "\"with Mahira and Abhay\"), pass hosts:[{name}] with the full names only: their look, "
          "views and voice come from the person's character library as they are, and the shot "
          "pictures start at once. Defaults: about 8 minutes, 16:9.",
          _make_podcast,
          {"topic": {"type": "string", "description": "The question or topic they debate."},
           "title": {"type": "string"},
           "minutes": {"type": "number", "description": "3-30, default 8."},
           "lenses": {"type": "string", "enum": ["left_right", "optimist_skeptic", "reform_tradition"],
                      "description": "Only if the person asked for exactly these sides; otherwise "
                                     "leave it out (the sides are drawn from the topic)."},
           "hosts": {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {
               "name": {"type": "string"}, "lens": {"type": "string", "description": "Their side or worldview."},
               "look": {"type": "string", "description": "Appearance: gender, age, hair, clothes."},
               "outfit": {"type": "string", "description": "Clothes for THIS podcast only (e.g. 'a fitted charcoal t-shirt'). A Library character is redrawn in it for this production; the Library copy is unchanged. Clothes asked for in the topic are found too."},
               "voice": {"type": "string", "description": "Voice description: gender, age, accent, manner."}}}},
           "aspect": {"type": "string", "enum": ["16:9", "9:16", "1:1"]},
           "language": {"type": "string", "description": "Language of the script, default English."},
           "focus": {"type": "string", "description": "Research focus or constraints."},
           "review": {"type": "array", "items": {"type": "string", "enum": ["research", "points"]},
                      "description": "Stop for the person to review these first (default: none)."}},
          ["topic"]),
    _tool("get_podcast", "Check a podcast",
          "Where a podcast run stands (status, progress, message); at a review gate the research "
          "or debate points; when done, project_id and editor_url. full=true adds the fact-checks, "
          "debate points and script.",
          _get_podcast, {"podcast_id": {"type": "string"}, "full": {"type": "boolean"}},
          ["podcast_id"], read_only=True),
    _tool("list_podcasts", "List podcasts", "The person's podcast runs, newest first.",
          _list_podcasts, read_only=True),
    _tool("continue_podcast", "Continue a podcast",
          "Continue a podcast waiting for review (status review_research or review_points). At "
          "review_points, `points` replaces the debate points (each: title, debateQuestion, "
          "aPosition, bPosition, factualGround, philosophicalVulnerability).",
          _continue_podcast,
          {"podcast_id": {"type": "string"},
           "points": {"type": "array", "items": {"type": "object"}}}, ["podcast_id"]),
    _tool("cancel_podcast", "Cancel a podcast",
          "Stop a podcast run now (frees the GPU). Use it the moment the person says stop or "
          "changes their mind about the topic.",
          _cancel_podcast, {"podcast_id": {"type": "string"}}, ["podcast_id"], destructive=True),
    _tool("recast_podcast_hosts", "Change a podcast's hosts",
          "Make the person's own characters (by name, e.g. from their Library) the two hosts of "
          "a podcast that is not built yet -- even while it runs. The research and fact-checks "
          "are kept; the script is written again with them, and their looks and voices are "
          "used. Use it when the person names the hosts they want after make_podcast started.",
          _recast_podcast_hosts, {"podcast_id": {"type": "string"},
                                  "hosts": {"type": "array", "items": {"type": "string"},
                                            "description": "the two names, host A first"}},
          ["podcast_id", "hosts"]),
    _tool("retry_podcast", "Retry a podcast",
          "Continue a failed or cancelled podcast from where it stopped (finished steps are kept).",
          _retry_podcast, {"podcast_id": {"type": "string"}}, ["podcast_id"]),
    _tool("get_voice_job", "Check a voice job",
          "A resing/song/speech job: when it has succeeded, audio_url and stems (links work for "
          "7 days; files are deleted after 90 days).",
          _get_voice_job, {"job_id": {"type": "string"}}, ["job_id"], read_only=True),
]
# 2026-12-12 (Batiyao's MCP guide: "every result is structuredContent with an outputSchema";
# "file inputs say what they take"). Schemas are deliberately open -- no required fields, any
# extra field allowed -- so a strict client never rejects a result for a field the studio adds.
_S, _N, _I = {"type": "string"}, {"type": ["number", "null"]}, {"type": ["integer", "null"]}
_JOB = {"status": {**_S, "description": "queued, running, succeeded, failed or cancelled"},
        "progress": {**_N, "description": "0-100"}, "message": {"type": ["string", "null"]},
        "queue_position": _I, "eta_seconds": _I, "error": _S, "next": _S}
_OUT = {
    "project": {"project_id": _S, "title": _S, "video_url": _S, "editor_url": _S, "page_url": _S,
                "video_has_sound": {"type": "boolean"}, **_JOB},
    "image": {"image_id": _S, "image_url": _S, **_JOB},
    "speech": {"speech_id": _S, "audio_url": _S, **_JOB},
    "music": {"music_id": _S, "audio_url": _S, "lyrics": _S, **_JOB},
    "podcast": {"podcast_id": _S, "project_id": _S, "editor_url": _S, "page_url": _S, **_JOB},
    "voice_job": {"job_id": _S, "audio_url": _S, **_JOB},
}
_OUT_OF = {"create_project": "project", "get_project": "project", "update_project": "project",
           "render_video": "project", "get_status": "project", "make_video": "project",
           "add_file": "project", "add_media": "project", "set_scenes": "project",
           "generate_image": "image", "get_image": "image",
           "generate_speech": "speech", "get_speech": "speech",
           "generate_music": "music", "get_music": "music",
           "make_podcast": "podcast", "get_podcast": "podcast", "continue_podcast": "podcast",
           "retry_podcast": "podcast", "get_voice_job": "voice_job", "resing_song": "voice_job",
           "sing_song": "voice_job", "speak_as_voice": "voice_job"}
_LISTS = {"list_projects": "projects", "list_images": "images", "list_speech": "speech",
          "list_music": "music", "list_podcasts": "podcasts", "list_voices": "voices"}
for _t in TOOLS:
    _spec = _t["spec"]
    for _k, _v in _spec["inputSchema"]["properties"].items():
        if _k.endswith("base64") and _v.get("type") == "string":
            _v["contentEncoding"] = "base64"
    _props = {}
    if _spec["name"] in _OUT_OF:
        _props = _OUT[_OUT_OF[_spec["name"]]]
    elif _spec["name"] in _LISTS:
        _props = {_LISTS[_spec["name"]]: {"type": "array", "items": {
            "type": "object", "properties": {"title": _S, "url": _S}, "additionalProperties": True}}}
    _spec["outputSchema"] = {"type": "object", "properties": _props, "additionalProperties": True}

_BY_NAME = {t["spec"]["name"]: t for t in TOOLS}


# --------------------------------------------------------------------------- protocol

def _result(msg_id, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _client_name(request: Request) -> str:
    """The OAuth client behind this bearer token ("Claude", "ChatGPT", ...), or ""."""
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        return ""
    row = db.one("SELECT c.name FROM oauth_tokens t LEFT JOIN oauth_clients c ON c.id=t.client_id "
                 "WHERE t.token_hash=? AND t.kind='access'", (oauth._h(header[7:].strip()),))
    return (row["name"] if row and row["name"] else "")[:80]


def _trim_args(args) -> str:
    """The call's arguments for the log: long strings cut, file bytes dropped."""
    def cut(v, depth=0):
        if isinstance(v, str):
            return v if len(v) <= 300 else v[:300] + f"…(+{len(v) - 300})"
        if isinstance(v, dict):
            return {k: ("<bytes>" if "base64" in k or k == "file" else cut(x, depth + 1))
                    for k, x in list(v.items())[:40]} if depth < 4 else "{…}"
        if isinstance(v, list):
            return [cut(x, depth + 1) for x in v[:30]] if depth < 4 else "[…]"
        return v
    try:
        return json.dumps(cut(args), ensure_ascii=False)[:4000]
    except (TypeError, ValueError):
        return ""


def _log_call(user, client: str, name: str, args: dict, ok: bool, error: str, started: float) -> None:
    try:
        db.run("INSERT INTO mcp_calls (user_id, client, tool, project_id, args, ok, error, ms, "
               "created_at) VALUES (?,?,?,?,?,?,?,?,?)",
               (user.id, client, str(name)[:80], str(args.get("project_id") or "")[:60] or None,
                _trim_args(args), 1 if ok else 0, (error or "")[:2000] or None,
                int((time.monotonic() - started) * 1000), db.now()))
    except Exception as exc:                                   # noqa: BLE001
        log.warning("could not log mcp call %s: %s", name, exc)
    log.info("mcp %s [%s] %s %s%s", user.username, client or "?", name, "ok" if ok else "REFUSED",
             f": {error[:200]}" if not ok and error else "")


async def _call_tool(user: auth.User, params: dict, base: str, client: str = "") -> dict:
    started = time.monotonic()
    out = await _call_tool_inner(user, params, base)
    args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
    err = out["content"][0]["text"] if out.get("isError") and out.get("content") else ""
    _log_call(user, client, params.get("name"), args, not out.get("isError"), err, started)
    return out


async def _call_tool_inner(user: auth.User, params: dict, base: str) -> dict:
    tool = _BY_NAME.get(params.get("name"))
    if tool is None:
        raise KeyError(params.get("name"))
    args = params.get("arguments") or {}
    try:
        out = tool["handler"](user, args if isinstance(args, dict) else {}, base)
        if inspect.isawaitable(out):
            out = await out
        preview = out.pop("_preview", None) if isinstance(out, dict) else None
        content = [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=1)}]
        structured = out if isinstance(out, dict) else {"result": out}
        if preview:
            # So the assistant can SEE what it made, and the person sees it in
            # the chat. A small JPEG: the full PNG is behind image_url.
            content.append({"type": "image", "mimeType": "image/jpeg",
                            "data": base64.b64encode(preview).decode()})
        # Ids and status as structured content too (Batiyao joins steps by project_id, image_id...).
        return {"content": content, "structuredContent": structured}
    except HTTPException as exc:
        # A refusal is an answer, not a protocol fault: the assistant should
        # read "plan the shots first" and act on it, so it goes back as the
        # tool's own output with isError set.
        return {"content": [{"type": "text", "text": str(exc.detail)}], "isError": True}
    except Exception:                                          # noqa: BLE001
        log.exception("tool %s failed", params.get("name"))
        return {"content": [{"type": "text", "text": "the studio hit an internal error"}],
                "isError": True}


async def _handle(user: auth.User, msg, base: str, client: str = "") -> dict | None:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return _error(None, -32600, "not a JSON-RPC 2.0 message")
    method, msg_id = msg.get("method"), msg.get("id")
    if method is None or "id" not in msg:
        return None                      # a notification, or a response we never asked for
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    if method == "initialize":
        wanted = params.get("protocolVersion")
        log.info("user %s initialized (%s, protocol %s)", user.username,
                 (params.get("clientInfo") or {}).get("name"), wanted)
        return _result(msg_id, {
            "protocolVersion": wanted if wanted in PROTOCOLS else PROTOCOLS[0],
            "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False},
                             "extensions": {jobskills.EXTENSION: {}}},
            "serverInfo": {"name": "story-studio", "title": "Story Studio", "version": "1.4.0"},
            "instructions": INSTRUCTIONS,
        })
    if method == "ping":
        return _result(msg_id, {})
    if method == "tools/list":
        # Logged so "my client still shows the old tools" can be told apart
        # from a server that never got asked.
        log.info("user %s listed tools (%d)", user.username, len(TOOLS))
        return _result(msg_id, {"tools": [t["spec"] for t in TOOLS]})
    if method in ("skills/list", "skills/get", "resources/list", "resources/read",
                  "resources/templates/list"):
        # 2026-12-12: the MCP Skills extension (SEP-2640), one skill per job, for Batiyao and any
        # other host that reads skills. app/jobskills.py; the files are app/skills/<name>/SKILL.md.
        try:
            return _result(msg_id, jobskills.handle(method, params, base))
        except KeyError as exc:
            return _error(msg_id, -32602, f"unknown skill or resource: {exc.args[0]}")
    if method == "tools/call":
        try:
            return _result(msg_id, await _call_tool(user, params, base, client))
        except KeyError as exc:
            return _error(msg_id, -32602, f"unknown tool {exc}")
    return _error(msg_id, -32601, f"method not found: {method}")


def _unauthorized(request: Request) -> JSONResponse:
    # The header is the whole discovery mechanism: it is how ChatGPT and Claude
    # learn where to send the person to sign in.
    return JSONResponse(
        {"error": "invalid_token",
         "error_description": "Sign in to Story Studio to use this server. "
                              f"See {service.base_url(request)}/install"},
        status_code=401,
        headers={"WWW-Authenticate":
                 f'Bearer resource_metadata="{oauth.resource_metadata_url(request)}"'})


def _mcp_off(request: Request, body=None) -> JSONResponse:
    base = service.base_url(request)
    msg = ("MCP is not enabled for this account. Story Studio's tools are offered to partners "
           f"as a paid A2A agent: {base}/.well-known/agent-card.json (x402, BuckBuck via "
           "Batiyao). Ask the studio's admin to turn MCP on for your account.")
    msg_id = body.get("id") if isinstance(body, dict) else None
    return JSONResponse(_error(msg_id, -32001, msg), status_code=403)


@router.post("/mcp")
async def mcp_post(request: Request):
    user = oauth.user_for_request(request)
    if user is None:
        return _unauthorized(request)
    if not auth.mcp_allowed(user.id):
        try:
            body = json.loads(await request.body())
        except ValueError:
            body = None
        log.info("MCP refused for %s (not enabled by the admin)", user.username)
        return _mcp_off(request, body)
    try:
        body = json.loads(await request.body())
    except ValueError:
        return JSONResponse(_error(None, -32700, "parse error"), status_code=400)
    base = service.base_url(request)
    client = _client_name(request)
    if isinstance(body, list):
        answers = [a for a in [await _handle(user, m, base, client) for m in body] if a is not None]
        return JSONResponse(answers) if answers else Response(status_code=202)
    answer = await _handle(user, body, base, client)
    return JSONResponse(answer) if answer is not None else Response(status_code=202)


@router.get("/mcp")
@router.delete("/mcp")
async def mcp_other(request: Request):
    user = oauth.user_for_request(request)
    if user is None:
        return _unauthorized(request)
    if not auth.mcp_allowed(user.id):
        return _mcp_off(request)
    # No server-initiated stream and no session to end; the spec's answer for
    # both is 405, and clients carry on with POST alone.
    return Response(status_code=405, headers={"Allow": "POST"})


for _problem in jobskills.check({t["spec"]["name"]: set(t["spec"]["inputSchema"]["properties"])
                                 for t in TOOLS}):
    log.error("job skill out of step with the tools: %s", _problem)


# --------------------------------------------------------------------------- the guide, published
# 2026-12-05: the same text as get_guide, for clients that install Agent Skills (SKILL.md), for the
# draft /.well-known/agent-skills discovery index, and as /llms.txt. Public: it holds no data.

from fastapi.responses import PlainTextResponse  # noqa: E402


# Agent Skills discovery, RFC v0.2.0 (github.com/cloudflare/agent-skills-discovery-rfc; 2026-12-12
# the owner: "make sure you update .well-known/agent-skills/index.json"): `$schema`, and per skill
# name / type / description / url / digest ("sha256:" + hex of the exact bytes served at url).
# GET and HEAD, application/json and text/markdown, Cache-Control, CORS (main.CORS_PREFIXES).
SKILLS_SCHEMA = "https://schemas.agentskills.io/discovery/0.2.0/schema.json"
SKILL_CACHE = {"Cache-Control": "public, max-age=300"}


def _skill_bytes(name: str, base: str) -> bytes | None:
    if name == agentguide.NAME:
        return agentguide.skill_md(base).encode("utf-8")     # names the server's own address
    return jobskills.file_bytes(name)


@router.api_route("/skills/{name}/SKILL.md", methods=["GET", "HEAD"])
@router.api_route("/.well-known/agent-skills/{name}/SKILL.md", methods=["GET", "HEAD"])
async def skill_file(name: str, request: Request):
    body = _skill_bytes(name, service.base_url(request))
    if body is None:
        raise HTTPException(404, "no such skill")
    return Response(body, media_type="text/markdown; charset=utf-8", headers=SKILL_CACHE)


@router.api_route("/.well-known/agent-skills/index.json", methods=["GET", "HEAD"])
@router.api_route("/.well-known/skills/index.json", methods=["GET", "HEAD"])
async def skills_index(request: Request):
    base = service.base_url(request)
    skills = []
    for name in [agentguide.NAME] + sorted(jobskills._FILES):
        body = _skill_bytes(name, base)
        digest = hashlib.sha256(body).hexdigest()
        skills.append({"name": name, "type": "skill-md",
                       "description": jobskills.frontmatter(body)["description"],
                       "url": f"{base}/.well-known/agent-skills/{name}/SKILL.md",
                       "digest": f"sha256:{digest}",
                       "sha256": digest})       # the pre-0.2.0 field; clients ignore unknown fields
    return JSONResponse({"$schema": SKILLS_SCHEMA, "skills": skills}, headers=SKILL_CACHE)


@router.api_route("/llms.txt", methods=["GET", "HEAD"])
async def llms_txt(request: Request):
    return PlainTextResponse(agentguide.llms_txt(service.base_url(request)))
