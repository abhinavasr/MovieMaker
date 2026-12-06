"""One picture from an outside agent -> a character or place, ready for every shot (2026-12-05).

The owner: "ideally the external agents should be able to give us a single multi pose image and
our own llm will be able to convert that to character or location asset", and "preference is that
the respective agents generate images of their own and we use them to generate videos".

So ChatGPT, Claude, Gemini... draw a turnaround / character sheet (or a place from several
angles) with their own image model and hand it over with the MCP tool add_character_sheet. Here:
  1. the picture becomes a studio picture;
  2. its panels are found: app/sheets.py's pure-Pillow splitter for the usual row of figures,
     else the thinking model's boxes (grids, columns, labelled sheets);
  3. the thinking model (qwen4, vision) looks at the sheet and each crop and says what it is:
     character / location / prop, a name, a description written for a picture model, a voice brief
     for a character, and which view each crop is (front, three_quarter, side, back, face / wide,
     reverse, detail, aerial);
  4. a reference is made (or updated) in the production with the front / establishing crop as its
     main picture and the other crops as its own views (marked the person's: never redrawn).
A single plain picture also works: it becomes the main picture and the studio draws the other
views itself (the usual turnaround).
"""
from __future__ import annotations

import base64
import io
import json
import logging

from fastapi import HTTPException
from PIL import Image, ImageOps

from app import auth, db, sheets
from app.config import cfg

log = logging.getLogger("studio.charsheet")

CHAR_VIEWS = ("front", "three_quarter", "side", "back", "face")
PLACE_VIEWS = ("main", "wide", "reverse", "detail", "aerial")
ALL_VIEWS = sorted(set(CHAR_VIEWS + PLACE_VIEWS + ("other",)))

SCHEMA = {
    "type": "object",
    "required": ["kind", "name", "description", "voice_brief", "panels"],
    "properties": {
        "kind": {"type": "string", "enum": ["character", "location", "prop"]},
        "name": {"type": "string"},
        "description": {"type": "string"},
        "voice_brief": {"type": "string"},
        "panels": {"type": "array", "items": {
            "type": "object", "required": ["view"],
            "properties": {"crop": {"type": "integer"},
                           "view": {"type": "string", "enum": ALL_VIEWS},
                           "single": {"type": "boolean"},
                           "problem": {"type": "string"},
                           "box": {"type": "array", "items": {"type": "integer"}}}}},
    },
}

# Judging crops: one answer per crop, numbered, with a verdict (2026-12-05: answers without crop
# numbers were matched by position, and Sankata's back view was saved as "side").
JUDGE_SCHEMA = {
    "type": "object",
    "required": ["kind", "name", "description", "voice_brief", "panels"],
    "properties": {
        **{k: v for k, v in SCHEMA["properties"].items() if k != "panels"},
        "panels": {"type": "array", "items": {
            "type": "object", "required": ["crop", "view", "single"],
            "properties": {"crop": {"type": "integer", "minimum": 1},
                           "view": {"type": "string", "enum": ALL_VIEWS},
                           "single": {"type": "boolean"},
                           "problem": {"type": "string"}}}},
    },
}

RULES = """You turn a reference sheet into a studio asset. The first picture is the whole sheet; \
any further pictures are numbered crops of it (crop 1, crop 2, ...).
Say:
- kind: character (a person, animal or creature), location (a place) or prop (an object).
- name: the name written on the sheet or given by the user; else a short fitting name.
- description: 2-4 sentences a picture model can draw from: for a character age, build, skin, \
hair, face, outfit with colours, distinctive marks, art style; for a place its layout, materials, \
light, era and style. Only what is visible. No camera or pose words.
- voice_brief: for a character ALWAYS one sentence for a voice designer (gender, age, accent if \
evident, pitch, manner) that fits them; "" for a place or prop.
- panels: for EACH crop, its view. Character views: front (full body facing camera), \
three_quarter, side, back, face (a head close-up). Place views: main (the clearest overall view), \
wide, reverse (looking the other way), detail (a close-up), aerial (from above). other = text, \
colour swatches, a different subject.
For each crop also judge the CUT: single = true if the crop shows ONE view of ONE subject, \
essentially whole. Thin slivers of a neighbouring figure at the edge and a slightly tight edge \
are FINE. single = false only if a second figure (or most of one) is in the crop, the subject is \
clearly cut off (a head, a leg or a large part missing), or the crop is a fragment, a label or \
empty background. When single is false, say why in problem (a few words).
If there are NO crops, find the panels yourself: give each panel's box as [x0, y0, x1, y1] in \
0-1000 coordinates of the sheet's width and height, around the figure or view only (not its label), \
and its view. A sheet that is one single view: one panel with box [0, 0, 1000, 1000]."""


def _b64(img: Image.Image, longest: int) -> str:
    im = img.copy()
    im.thumbnail((longest, longest))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def _cpu_crops(path: str) -> list[Image.Image]:
    """The usual row of standing figures, cut by the Pillow splitter (in its left-to-right order)."""
    if not sheets.is_sheet(path):
        return []
    parts = sheets.split(path) or {}
    order = [k for k in ("front", "three_quarter", "side", "back") if k in parts] + \
            sorted(k for k in parts if k.startswith("extra_")) + (["face"] if "face" in parts else [])
    return [parts[k] for k in order]


async def _ask(sheet: Image.Image, crops: list[Image.Image], hint: str) -> dict:
    """One look by the thinking model (vision). The caller holds the GPU turn."""
    from app import agent
    images = [_b64(sheet, 1280)] + [_b64(c, 512) for c in crops[:8]]
    user = (f"The user says: {hint}\n" if hint else "") + \
        (f"There are {len(crops[:8])} crops after the sheet (crop 1 is the second picture). "
         f"Give exactly {len(crops[:8])} panels, one per crop, each with its crop number, its view "
         "and your verdict on the cut." if crops else
         "There are no crops: find the panels and give their boxes.")
    res = await agent._ollama("/api/chat", {
        "model": cfg.PLANNER_MODEL, "stream": False, "think": False,
        "format": JUDGE_SCHEMA if crops else SCHEMA,
        "messages": [{"role": "system", "content": RULES},
                     {"role": "user", "content": user, "images": images}],
        "options": {"num_ctx": 16384, "temperature": 0.2, "num_predict": 1500}}, timeout=600)
    return agent._parse_json((res.get("message") or {}).get("content", "")) or {}


async def _look(sheet: Image.Image, crops: list[Image.Image], hint: str) -> dict:
    """One look in its own GPU turn (kept for single checks)."""
    from app import agent
    turn = agent.GpuTurn(None)
    await turn.acquire()
    try:
        return await _ask(sheet, crops, hint)
    finally:
        await turn.release()


def _judged(seen: dict, crops: list[Image.Image]) -> list[tuple[str, bool, str, Image.Image]]:
    """(view, single, problem, crop) per crop, from the model's answer (missing = not judged ok)."""
    panels = [p for p in seen.get("panels") or [] if isinstance(p, dict)]
    by = {}
    for p in panels:
        if str(p.get("crop", "")).lstrip("-").isdigit():
            by[int(p["crop"])] = p
    if not by and len(panels) == len(crops):
        by = {i: p for i, p in enumerate(panels, 1)}        # unnumbered but complete: in order
    out = []
    for i, c in enumerate(crops, 1):
        p = by.get(i) or {}
        out.append((str(p.get("view") or "other"), bool(p) and p.get("single") is True,
                    str(p.get("problem") or ("not judged" if not p else "")), c))
    return out


def _bad(judged) -> list[str]:
    """Why a set of crops can't be used as is: unjudged, merged or cut crops, or a view twice."""
    why = [f"crop {i}: {prob or 'not one complete view'}" for i, (v, ok, prob, _c) in
           enumerate(judged, 1) if not ok and (v != "other" or prob == "not judged")]
    views = [v for v, ok, _p, _c in judged if ok and v != "other"]
    dup = sorted({v for v in views if views.count(v) > 1})
    if dup:
        why.append("the same view twice: " + ", ".join(dup))
    return why


async def _manage(sheet: Image.Image, crops: list[Image.Image], hint: str,
                  rounds: int = 3) -> tuple[dict, list, dict]:
    """The thinking model checks the cut and manages it when it is wrong (2026-12-05, the owner:
    "let the cutter invoke the local llm to evaluate and manage if needed" and "DONT HARDCODE
    THINGS, let the local llm process if you fail").

    1. The splitter's crops (if any) are labelled and judged by the model: one whole view each?
    2. If any is merged, cut off, unidentifiable or a repeated view -- or there were no crops --
       the model boxes the views on the whole sheet; its crops are judged; whatever it judges wrong
       goes back to it with its own complaints and the boxes it gave, for corrected boxes. Up to
       `rounds` times. A view judged good in any round is kept.
    One GPU turn for all of it. Returns (what the model said, [(view, crop)], report)."""
    from app import agent
    report: dict = {"passes": []}
    turn = agent.GpuTurn(None)
    await turn.acquire()
    try:
        meta: dict = {}
        if crops:
            seen = await _ask(sheet, crops, hint)
            meta = seen
            judged = _judged(seen, crops)
            why = _bad(judged) + [f"crop {i}: not recognised as any view" for i, (v, ok, _p, _c)
                                  in enumerate(judged, 1) if v == "other"]
            report["passes"].append({"step": "splitter crops judged", "crops": len(crops),
                                     "problems": why})
            if not why:
                return meta, [(v, c) for v, _ok, _p, c in judged], report
        kept: dict[str, Image.Image] = {}
        feedback = ""
        for n in range(1, rounds + 1):
            boxes = await _ask(sheet, [], hint + feedback)
            meta = {**boxes, **{k: v for k, v in meta.items() if k != "panels" and v}}
            panels = [p for p in boxes.get("panels") or [] if isinstance(p, dict)]
            recut = _box_crops(sheet, panels)
            if not recut:
                report["passes"].append({"step": f"round {n}: no usable boxes"})
                continue
            seen = await _ask(sheet, [c for _v, c in recut], hint)
            judged = _judged(seen, [c for _v, c in recut])
            complaints = []
            for (bv, _bc), (v, ok, prob, c), p in zip(recut, judged, panels):
                view = v if v != "other" else bv
                if ok and view != "other":
                    kept.setdefault(view, c)
                else:
                    complaints.append(f"the {bv} box {p.get('box')} -- {prob or 'not one whole view'}")
            report["passes"].append({"step": f"round {n}: model boxes judged", "crops": len(recut),
                                     "kept": sorted(kept), "problems": complaints})
            if not complaints:
                break
            feedback = ("\nYour previous boxes on this sheet had problems: " + "; ".join(complaints) +
                        ". Give corrected boxes for EVERY view on the sheet, each tightly around one "
                        "whole figure or view, nothing of it cut off.")
        order = list(CHAR_VIEWS) + list(PLACE_VIEWS) + ["other"]
        return meta, sorted(kept.items(), key=lambda kv: order.index(kv[0])
                            if kv[0] in order else 99), report
    finally:
        await turn.release()


def _box_crops(sheet: Image.Image, panels: list[dict]) -> list[tuple[str, Image.Image]]:
    W, H = sheet.size
    out = []
    for p in panels:
        b = p.get("box")
        if not (isinstance(b, list) and len(b) == 4):
            continue
        x0, y0, x1, y1 = (max(0, min(1000, int(v))) for v in b)
        if x1 - x0 < 60 or y1 - y0 < 60:
            continue
        if (x1 - x0) * (y1 - y0) > 940 * 940 and len(panels) > 1:
            continue                                     # "the whole sheet" among real panels
        out.append((str(p.get("view") or "other"),
                    sheet.crop((x0 * W // 1000, y0 * H // 1000, x1 * W // 1000, y1 * H // 1000))))
    return out


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def import_sheet(project, user: auth.User, raw: bytes, *, name: str = "", kind: str = "",
                       description: str = "", voice: str = "", person_chose: bool = False,
                       filename: str = "sheet.png") -> dict:
    """Make (or update) a character / location / prop from one picture. Returns what was made."""
    from app import editor
    pid = project["id"]
    sheet_id = editor._import_picture(user, filename, raw)
    path = db.one("SELECT path FROM images WHERE id=?", (sheet_id,))["path"]
    with Image.open(path) as im:
        sheet = ImageOps.exif_transpose(im).convert("RGB")

    crops = _cpu_crops(path)
    hint = "; ".join(x for x in (f"name: {name}" if name else "", f"kind: {kind}" if kind else "",
                                 description) if x)
    report: dict = {}
    managed: list | None = None
    try:
        seen, managed, report = await _manage(sheet, crops, hint)
    except Exception as exc:                                   # noqa: BLE001
        log.warning("%s: the thinking model could not read the sheet: %s", pid, exc)
        seen = {}

    kind = kind or seen.get("kind") or "character"
    if kind not in ("character", "location", "prop"):
        raise HTTPException(400, "kind must be character, location or prop")
    name = (name or seen.get("name") or ("Place" if kind == "location" else "Character")).strip()[:80]
    desc = (description or seen.get("description") or "").strip()
    brief = (voice or seen.get("voice_brief") or "").strip() if kind == "character" else ""

    # Which crop is which view: the model's checked cut, else (model unavailable) the splitter's.
    labelled: list[tuple[str, Image.Image]] = list(managed or [])
    panels = seen.get("panels") if isinstance(seen.get("panels"), list) else []
    if labelled:
        pass
    elif crops and managed is None:
        by_crop = {int(p["crop"]): str(p.get("view") or "other") for p in panels
                   if isinstance(p, dict) and str(p.get("crop", "")).lstrip("-").isdigit()}
        default = list(CHAR_VIEWS if kind == "character" else PLACE_VIEWS)
        for i, c in enumerate(crops, 1):
            labelled.append((by_crop.get(i) or (default[i - 1] if i <= len(default) else "other"), c))
    if not labelled and managed == [] and seen:
        # The model looked and found no usable view. Using the whole sheet as the main picture
        # would draw every shot from N copies of the character (2026-11-25), so say what to send.
        raise HTTPException(422, (
            "this picture could not be cut into clean single views (" +
            "; ".join(p for x in report.get("passes", []) for p in x.get("problems", [])[:3]) +
            "). Send a sheet with clear empty space between the views on a plain background, or "
            "one single full-body picture (the studio then draws the other views)."))
    if not labelled:
        labelled = [("front" if kind == "character" else "main", sheet)]

    views = CHAR_VIEWS if kind == "character" else PLACE_VIEWS
    lead = "front" if kind == "character" else "main"
    chosen: dict[str, Image.Image] = {}
    extras: list[Image.Image] = []
    for view, img in labelled:
        if view in views and view not in chosen:
            chosen[view] = img
        elif view != "other":
            extras.append(img)
    if lead not in chosen:                                     # the first usable panel leads
        first = next((v for v in views if v in chosen), None)
        chosen[lead] = chosen.pop(first) if first else (extras.pop(0) if extras else sheet)

    ids = {k: editor._import_picture(user, f"{name}-{k}.png", _png(im)) for k, im in chosen.items()}
    extra_ids = [editor._import_picture(user, f"{name}-extra{i}.png", _png(im))
                 for i, im in enumerate(extras[:editor.MAX_EXTRA_PHOTOS], 1)]

    have = editor.ref_by_name(pid, name)
    if have is None:
        rid = editor.add_ref(project, kind, name, desc, image_id=None, user=user,
                             voice_design=brief, approved=person_chose)
    else:
        rid = have["id"]
        if desc:
            db.run("UPDATE prod_refs SET description=? WHERE id=?", (desc[:1500], rid))
    angles = {}
    mine = []
    place_keys = {"wide", "reverse", "detail", "aerial"}
    for k, iid in ids.items():
        if k == lead:
            continue
        if kind == "character" and k in CHAR_VIEWS or kind == "location" and k in place_keys:
            angles[k] = iid
            mine.append(k)
    for n, iid in enumerate(extra_ids, 1):
        angles[f"photo_{n}"] = iid
        mine.append(f"photo_{n}")
    if mine:
        angles["_mine"] = sorted(mine)
    db.run("UPDATE prod_refs SET image_id=?, angles=? WHERE id=?",
           (ids[lead], json.dumps(angles), rid))
    if kind == "character":
        db.run("UPDATE prod_refs SET approved=? WHERE id=?", (1 if person_chose else 0, rid))
    if kind in ("character", "location") and len(ids) + len(extra_ids) <= 1:
        editor._want_angles(pid, rid)                    # one plain picture: draw the other views
    editor._touch(pid)
    log.info("%s: sheet -> %s %r (views %s, %d extra; read by model: %s)", pid, kind, name,
             ",".join(sorted(ids)), len(extra_ids), bool(seen))
    return {"ref_id": rid, "name": name, "kind": kind, "description": desc,
            "voice_brief": brief or None, "views": sorted(ids), "extra_pictures": len(extra_ids),
            "sheet_image_id": sheet_id, "read_by_model": bool(seen), "cut_check": report,
            "look_chosen": bool(person_chose) if kind == "character" else None,
            "views_drawn_by_studio": len(ids) + len(extra_ids) <= 1 and kind != "prop"}
