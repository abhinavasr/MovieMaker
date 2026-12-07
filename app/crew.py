"""The crew: a multi-agent picture pipeline that runs on the studio's own model (2026-12-05).

The owner, after EP04 ("we are doing piece meal job!"): "design multi agent system; 1 for
character 1 for review, 1 for story, 1 for story connects, 1 for shots ... do a research to
understand all the agent personas ... then build it", and "build the system so claude token spent
are minimized by delegating to local agent". Research (FilmAgent, MovieAgent, ViMax, AnimeAgent,
Google co-director, TIFA/DSG/VIEScore) says: the gains come from structured PRE-PRODUCTION
artifacts (character bank, world/continuity state, per-shot spec), a critic that asks ATOMIC
questions generated from those artifacts (describe first, never shown the planner's reasoning),
at most 2 refinement rounds, and selection against the ORIGINAL spec.

ONE local model (cfg.PLANNER_MODEL), six personas, each the single writer of its artifact:
  Showrunner          -> bible      logline, tone, style lock, intent per scene; runs the loop
  Story Editor        -> beats      per scene: the moment, its OWN emotion, cause -> effect, must-show
  Character Designer  -> characters per character: species, anatomy rules, identity traits (from the card)
  Continuity          -> ledger     world rules; per scene: who is present, props (count, holder, how),
                                    location, time of day, link to the previous scene
  Shot Planner        -> specs      per scene: composition, camera, each character's position/action/
                                    expression, the image prompt written FROM the spec, references
  Picture Critic      -> verdicts   blind description, then code-built questions; never sees the prompt
Everything lives in project params["_crew"]; shot opts get `_review` (for review_scenes) and
`_needs_help`. The GPU is shared: the model's turns and the picture jobs alternate in phases.
"""
from __future__ import annotations

import asyncio
import base64
import io
import hashlib
import json
import logging
import random
from pathlib import Path

from app import db
from app.config import cfg

log = logging.getLogger("studio.crew")

MAX_ROUNDS = 2                 # research: more rounds add judge noise, not quality
IMAGE_WAIT_S = 900
_tasks: dict[str, asyncio.Task] = {}


# --------------------------------------------------------------------------- plumbing

def _jl(raw, default):
    try:
        return json.loads(raw) if raw else default
    except (TypeError, ValueError):
        return default


def _state(pid: str) -> dict:
    p = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,)))
    return p.get("_crew") or {}


def _save(pid: str, st: dict) -> None:
    p = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,)))
    p["_crew"] = st
    db.set_params(pid, p)


def _note(pid: str, st: dict, text: str) -> None:
    st.setdefault("log", []).append(f"{db.now():.0f} {text}")
    st["log"] = st["log"][-60:]
    st["message"] = text
    _save(pid, st)
    log.info("%s crew: %s", pid, text)


async def _ask(system: str, content: str, schema: dict, images: list[bytes] | None = None,
               temperature: float = 0.3, num_predict: int = 1500) -> dict:
    from app import agent
    msg = {"role": "user", "content": content}
    if images:
        msg["images"] = [base64.b64encode(b).decode() for b in images]
    res = await agent._ollama("/api/chat", {
        "model": cfg.PLANNER_MODEL, "stream": False, "think": False, "format": schema,
        "messages": [{"role": "system", "content": system}, msg],
        "options": {"num_ctx": 24576, "temperature": temperature, "num_predict": num_predict}},
        timeout=900)
    return agent._parse_json((res.get("message") or {}).get("content", "")) or {}


def _jpeg(path_or_bytes, longest: int = 1024) -> bytes:
    from PIL import Image
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((longest, longest))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def _shots(pid: str) -> list:
    from app import service
    return service.shots_of(pid)


def _refs(pid: str, kinds=("character", "location", "prop", "style")) -> list:
    return [r for r in db.query("SELECT * FROM prod_refs WHERE project_id=? ORDER BY idx", (pid,))
            if r["kind"] in kinds]


def _story_block(pid: str, nums: list[int] | None = None) -> str:
    """`nums`: the scenes the crew draws (their own numbers) -- a podcast's 23 shots are 3
    camera set-ups, and its beats and ledger are about those 3 pictures."""
    from app import shotpics
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    shots = _shots(pid)
    cast = _refs(pid)
    return (f"STORY: {(project['story'] or '').strip()[:2500]}\n"
            f"STYLE CHOSEN BY THE PERSON: {shotpics.production_style(pid) or '(not given)'}\n"
            "CAST:\n" + "\n".join(f"- {r['name']} ({r['kind']}): {(r['description'] or '')[:350]}" for r in cast) +
            "\nSCENES (the person's or their agent's, in order):\n" +
            "\n".join(f"{i}. {s['title']}: {(s['prompt'] or '')[:400]}" for i, s in enumerate(shots, 1)
                      if not nums or i in nums))


# --------------------------------------------------------------------------- personas

BIBLE_SCHEMA = {"type": "object", "properties": {
    "logline": {"type": "string"}, "tone": {"type": "string"}, "style_lock": {"type": "string"},
    "audience": {"type": "string"}},
    "required": ["logline", "tone", "style_lock", "audience"]}
SHOWRUNNER = """You are the SHOWRUNNER of a short film made by AI models. Write the story bible:
`logline` (one sentence), `tone`, `audience`, and `style_lock` -- ONE precise description of the
visual style every picture must share (medium, rendering, palette, lighting, level of detail),
built from the style the person chose; never switch medium (a 3D cartoon stays a 3D cartoon). JSON."""

BEATS_SCHEMA = {"type": "object", "properties": {"scenes": {"type": "array", "items": {
    "type": "object", "properties": {
        "scene": {"type": "integer"}, "moment": {"type": "string"}, "emotion": {"type": "string"},
        "cause": {"type": "string"}, "must_show": {"type": "array", "items": {"type": "string"}}},
    "required": ["scene", "moment", "emotion", "must_show"]}}, "issues": {"type": "array",
    "items": {"type": "string"}}}, "required": ["scenes"]}
STORY_EDITOR = """You are the STORY EDITOR. For EVERY scene write: `moment` -- the single instant
its first frame shows (the start of the scene, before its main event happens); `emotion` -- THIS
scene's own feeling (never another scene's); `cause` -- what earlier scene leads here;
`must_show` -- 1-4 concrete things the frame must show for the story to read (who does what, with
what). `issues`: real logic problems in the scenes (missing cause, wrong order), else []. JSON."""

CHAR_SCHEMA = {"type": "object", "properties": {
    "species": {"type": "string"}, "anatomy_rules": {"type": "array", "items": {"type": "string"}},
    "traits": {"type": "array", "items": {"type": "string"}},
    "not_to_confuse_with": {"type": "string"}},
    "required": ["species", "anatomy_rules", "traits", "not_to_confuse_with"]}
CHARACTER_DESIGNER = """You are the CHARACTER DESIGNER. The picture is the character's APPROVED
reference card. Write: `species` (what they are); `anatomy_rules` -- ONLY for a body unlike an
ordinary person's (an animal, a creature, a robot); for an ordinary human write [] (people hold
things in their hands, change clothes, take hats off -- none of that is a rule). Otherwise 1-3
NEVER-rules about ONLY how it holds or carries things and which limbs it has -- each something a picture can visibly break,
true in every pose ("never hands or fingers: if it holds something, it is in its mouth", "never
arms: it holds things only in its beak; it has wings"), not behaviours that depend on the pose -- never about its mouth shape, lips, teeth or face, which the film's style decides; `traits` -- 3-5 BIG features that
tell them apart from the other characters at a glance, visible even in a wide shot (build and size,
age, hair, skin or body colour, the main outfit colours) -- never small details (moles, freckles,
stitching, jewellery, glasses on a cord), never mouth, tongue, teeth or eye details; and
`not_to_confuse_with` -- what a model wrongly draws instead ("a white duck", "a winged person").
JSON only."""

LEDGER_SCHEMA = {"type": "object", "properties": {
    "world_rules": {"type": "array", "items": {"type": "string"}},
    "scenes": {"type": "array", "items": {"type": "object", "properties": {
        "scene": {"type": "integer"}, "present": {"type": "array", "items": {"type": "string"}},
        "props": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "count": {"type": "integer"},
            "holder": {"type": "string"}, "how": {"type": "string"}, "in_frame": {"type": "boolean"}},
            "required": ["name", "count", "holder", "how", "in_frame"]}},
        "location": {"type": "string"}, "time_of_day": {"type": "string"},
        "links_to": {"type": "integer"}},
        "required": ["scene", "present", "props", "location", "time_of_day", "links_to"]}}},
    "required": ["world_rules", "scenes"]}
CONTINUITY = """You are the CONTINUITY SUPERVISOR. Write `world_rules`: 3-8 facts true in EVERY
picture where their subjects appear (how many of an object exist -- ONE stick, not two -- how
things are held and with what, what each creature is and is not). Then for EVERY scene: `present`
(the cast names in its first frame, only them), `props` (each object that matters: `count`, who
`holder`s it and `how`, e.g. "stick", 1, "Sankata and Vikata", "the two ends in their beaks; the
turtle bites the middle", and `in_frame` -- false when it is out of the picture, e.g. a kite
"off-frame above" that the characters look at), `location`, `time_of_day`, and `links_to` -- the number of the earlier
scene this one continues in the same place and moment (its frame is a reference), or 0. JSON."""

SPEC_SCHEMA = {"type": "object", "properties": {
    "composition": {"type": "string"}, "camera": {"type": "string"},
    "characters": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "position": {"type": "string"}, "action": {"type": "string"},
        "expression": {"type": "string"}}, "required": ["name", "position", "action", "expression"]}},
    "prompt": {"type": "string"}},
    "required": ["composition", "camera", "characters", "prompt"]}
SHOT_PLANNER = """You are the SHOT PLANNER (storyboard artist and cinematographer). From the
artifacts below, write the spec of ONE scene's first frame: `composition`, `camera` (shot size,
angle), and for each character PRESENT: `position` in frame, `action` (what their body does --
obeying their anatomy rules), `expression` (this scene's emotion). Then `prompt` for the picture
model, 70-130 words, present tense, written FROM the spec: the style lock word for word, every
present character by name with their traits, each prop with its count and exactly who holds it
how, the location and light. Say each fact positively ("holds the stick's end in his beak");
never write camera moves, sound or on-screen text. JSON only."""

RULE_CHECK_SCHEMA = {"type": "object", "properties": {"checks": {"type": "array", "items": {
    "type": "object", "properties": {"n": {"type": "integer"}, "shown_true_in_card": {"type": "boolean"},
                                     "true_in_every_pose": {"type": "boolean"}, "why": {"type": "string"}},
    "required": ["n", "shown_true_in_card", "true_in_every_pose", "why"]}}}, "required": ["checks"]}
RULE_CHECKER = """You check a character designer's rules against the character's APPROVED reference card
(the picture). For each numbered rule answer: `shown_true_in_card` -- does the card itself obey it
(a rule the card breaks is wrong: e.g. "tail never visible" when the card shows the tail);
`true_in_every_pose` -- would EVERY correct picture of this character obey it, from any angle, in any
pose or action, including ordinary things the story may need (holding or carrying something,
another angle, another time of day)? Their usual outfit, hair and colours DO count as true in every
picture (a film keeps a character's look). A rule about what they do or hold that only holds in
some pictures is wrong, and so is a detail too small to see in a wide shot. `why` in a few words.
JSON only."""

CRITIC = """You are the PICTURE CRITIC. You have NOT seen how this picture was made. First write
`description`: what the picture literally shows -- every creature and person (what species it
really looks like), how many of each object, what is holding what WITH WHICH BODY PART, the
setting, the style. Then answer each question by its id: `observed` (what you see about it, from
the picture, not from the question) and `pass` (does the picture match the expectation). Judge
characters against THEIR CARDS and the film's style (a stylised cartoon goose that matches its card
IS that goose), never against real-world taxonomy. Be literal and strict about what is held, how
many objects there are and which body part does what: a stick resting on a turtle's hands is NOT held in his mouth; a bird holding
something in its feet does NOT hold it in its beak; a white duck is NOT a bar-headed goose; two
sticks are not one. JSON only."""
CRITIC_SCHEMA = {"type": "object", "properties": {
    "description": {"type": "string"},
    "answers": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "observed": {"type": "string"}, "pass": {"type": "boolean"}},
        "required": ["id", "observed", "pass"]}}},
    "required": ["description", "answers"]}

REVISE_SCHEMA = SPEC_SCHEMA
SHOT_REVISER = SHOT_PLANNER + """
REVISION: the picture drawn from the previous spec FAILED the critic's questions listed below.
Rewrite the spec and prompt so the next picture cannot fail them again (be more explicit about the
failed facts, put them early in the prompt), without changing anything that passed."""


# --------------------------------------------------------------------------- pre-production

async def _preproduction(pid: str, user, st: dict, turn) -> None:
    from app import editor, shotpics
    shots = _shots(pid)
    eshots = editor.ordered_shots(pid)
    nums = [n for n, s in enumerate(shots, 1) if editor.crew_draws(pid, s, eshots)]
    story = _story_block(pid, nums)
    budget = max(3000, 260 * len(nums))         # beats and ledger write one entry per scene
    if not st.get("bible"):
        _note(pid, st, "showrunner: story bible")
        st["bible"] = await _ask(SHOWRUNNER, story, BIBLE_SCHEMA)
        await turn.renew()
    if not st.get("beats"):
        _note(pid, st, "story editor: beats")
        out = await _ask(STORY_EDITOR, f"BIBLE: {json.dumps(st['bible'])}\n{story}", BEATS_SCHEMA, num_predict=budget)
        st["beats"] = {str(b.get("scene")): b for b in out.get("scenes") or [] if isinstance(b, dict)}
        st["story_issues"] = out.get("issues") or []
        await turn.renew()
    chars = st.setdefault("characters", {})
    for r in _refs(pid, ("character",)):
        if (chars.get(r["name"]) or {}).get("image") == r["image_id"]:
            continue
        card = shotpics.cast_card(user, r)
        if not card:
            continue
        _note(pid, st, f"character designer: {r['name']}")
        out = await _ask(CHARACTER_DESIGNER, f"{r['name']}: {(r['description'] or '')[:500]}",
                         CHAR_SCHEMA, images=[_jpeg(card[1], 1024)], num_predict=600)
        # A rule the card itself breaks, or one only some poses obey, fails right pictures
        # (2026-12-06: "never a visible tail when wearing the scarf" failed all 3 scenes). The
        # same model checks each rule and trait against the card; only the ones that hold stay.
        items = [("anatomy_rules", x) for x in out.get("anatomy_rules") or []] + \
                [("traits", x) for x in out.get("traits") or []]
        if items:
            chk = await _ask(RULE_CHECKER, "\n".join(f"{i}. {t}" for i, (_k, t) in enumerate(items, 1)),
                             RULE_CHECK_SCHEMA, images=[_jpeg(card[1], 1024)], num_predict=900)
            bad = {c.get("n") for c in chk.get("checks") or [] if isinstance(c, dict)
                   and not (c.get("shown_true_in_card") and c.get("true_in_every_pose"))}
            dropped = [t for i, (_k, t) in enumerate(items, 1) if i in bad]
            for k in ("anatomy_rules", "traits"):
                out[k] = [t for i, (kk, t) in enumerate(items, 1) if kk == k and i not in bad]
            if dropped:
                _note(pid, st, f"character designer: {r['name']}: dropped {len(dropped)} rule(s) the card does not support")
                out["dropped"] = dropped
        chars[r["name"]] = {**out, "image": r["image_id"], "ref_id": r["id"]}
        await turn.renew()
    if not st.get("ledger"):
        _note(pid, st, "continuity: world rules and scene ledger")
        out = await _ask(CONTINUITY, f"BIBLE: {json.dumps(st['bible'])}\nCHARACTERS: "
                         f"{json.dumps({k: {x: v[x] for x in ('species', 'anatomy_rules')} for k, v in chars.items()})}\n"
                         f"BEATS: {json.dumps(st['beats'])}\n{story}", LEDGER_SCHEMA, num_predict=max(4000, budget))
        st["ledger"] = {"world_rules": out.get("world_rules") or [],
                        "scenes": {str(x.get("scene")): x for x in out.get("scenes") or [] if isinstance(x, dict)}}
        await turn.renew()
    _save(pid, st)


def _sig(*parts) -> str:
    return hashlib.sha1("\x1f".join(str(p or "") for p in parts).encode()).hexdigest()[:16]


def _forget_stale(st: dict, pid: str, shots: list) -> None:
    """Artifacts follow the production: a changed story redoes the bible; changed, added or
    reordered scenes redo the beats and the ledger (they are about every scene) and drop that
    scene's spec, pictures and verdict (keyed by scene number)."""
    project = db.one("SELECT story FROM projects WHERE id=?", (pid,))
    story = _sig(project["story"] if project else "")
    if st.get("story_sig") not in (None, story):
        for k in ("bible", "beats", "ledger", "story_issues"):
            st.pop(k, None)
    st["story_sig"] = story
    ids = [s["id"] for s in shots]
    srcs = [_sig(s["title"], s["prompt"]) for s in shots]
    old_ids, old_srcs = st.get("ids") or [], st.get("srcs") or []
    if (old_ids or old_srcs) and (old_ids != ids or old_srcs != srcs):
        for k in ("beats", "ledger", "story_issues"):
            st.pop(k, None)
        for n in range(1, max(len(ids), len(old_ids)) + 1):
            i = n - 1
            same = i < len(ids) and i < len(old_ids) and ids[i] == old_ids[i] and \
                i < len(old_srcs) and srcs[i] == old_srcs[i]
            if not same:
                for k in ("specs", "chosen", "verdicts"):
                    (st.get(k) or {}).pop(str(n), None)
    st["ids"], st["srcs"] = ids, srcs


def _fixed_prefix(st: dict) -> str:
    """The artifacts every shot-level call shares, in the same order (prefix caching)."""
    chars = st.get("characters") or {}
    return (f"STORY BIBLE: {json.dumps(st.get('bible') or {})}\n"
            f"WORLD RULES: {json.dumps((st.get('ledger') or {}).get('world_rules') or [])}\n"
            "CHARACTER BIBLE:\n" + "\n".join(
                f"- {n}: {c.get('species')}; anatomy: {'; '.join(c.get('anatomy_rules') or [])}; "
                f"traits: {'; '.join(c.get('traits') or [])}; never draw as: {c.get('not_to_confuse_with')}"
                for n, c in chars.items()))


def _scene_facts(st: dict, n: int, shot) -> str:
    beat = (st.get("beats") or {}).get(str(n)) or {}
    led = ((st.get("ledger") or {}).get("scenes") or {}).get(str(n)) or {}
    return (f"SCENE {n}: \"{shot['title']}\" -- {(shot['prompt'] or '')[:500]}\n"
            f"BEAT: {json.dumps(beat)}\nLEDGER: {json.dumps(led)}")


async def _plan(pid: str, st: dict, n: int, shot, failures: list[str] | None = None,
                note: str | None = None) -> dict:
    content = _fixed_prefix(st) + "\n" + _scene_facts(st, n, shot)
    if failures or note:
        content += (f"\nPREVIOUS SPEC: {json.dumps((st.get('specs') or {}).get(str(n)) or {})}"
                    + (f"\nFAILED: " + "; ".join(failures) if failures else "")
                    + (f"\nTHE PERSON'S NOTE: {note}" if note else ""))
        return await _ask(SHOT_REVISER, content, REVISE_SCHEMA, num_predict=1400)
    return await _ask(SHOT_PLANNER, content, SPEC_SCHEMA, num_predict=1400)


# --------------------------------------------------------------------------- critic (questions by code)

def questions(st: dict, n: int, spec: dict) -> list[dict]:
    """Atomic questions from the artifacts (DSG-style: a presence question is the parent of the
    character's other questions). The model never writes them, so they cannot drift."""
    chars = st.get("characters") or {}
    led = ((st.get("ledger") or {}).get("scenes") or {}).get(str(n)) or {}
    beat = (st.get("beats") or {}).get(str(n)) or {}
    present = [c for c in (led.get("present") or [c.get("name") for c in spec.get("characters") or []]) if c]
    pos = {c.get("name"): c for c in spec.get("characters") or []}
    qs = []
    for name in present:
        c = chars.get(name) or {}
        p = pos.get(name) or {}
        # Presence is a MUST; the exact staging is not (2026-12-06: "present, centre-left, seated,
        # body angled three-quarters..." failed right pictures for a slightly different pose).
        qs.append({"id": f"P:{name}", "must": True, "tag": "CHARACTER", "card": name,
                   "ask": f"Which figure in picture 1 is {name}, the character on {name}'s card?",
                   "expect": f"{name} is in the frame and is recognisably the character on the card "
                             "(the same design, in the film's style -- not a different creature)"})
        if p.get("position") or p.get("action"):
            qs.append({"id": f"B:{name}", "parent": f"P:{name}", "must": False, "tag": "SHOT",
                       "ask": f"Where is {name} and what is {name} doing?",
                       "expect": f"{p.get('position') or ''}; {p.get('action') or ''}".strip("; ")})
        for i, rule in enumerate(c.get("anatomy_rules") or []):
            qs.append({"id": f"A:{name}:{i}", "parent": f"P:{name}", "must": True, "tag": "CHARACTER",
                       "ask": f"Look at {name}'s body: what does it use to hold or touch things, and what limbs does it have?",
                       "expect": rule})
        if c.get("traits"):
            qs.append({"id": f"I:{name}", "parent": f"P:{name}", "must": True, "tag": "CHARACTER",
                       "card": name,
                       "ask": f"Compare {name} in picture 1 with {name}'s card: build, colours, markings.",
                       # The same character overall, judged on the big features; one small detail the
                       # shot is too wide or too dark to show is not a failure (2026-12-06: moles and
                       # stitch texture failed 5 right pictures).
                       "expect": f"recognisably the same character as the card: most of these match -- "
                                 + "; ".join(c["traits"]) + (f" (NOT {c['not_to_confuse_with']})"
                                                             if c.get("not_to_confuse_with") else "")})
    for i, pr in enumerate(led.get("props") or []):
        if pr.get("in_frame") is False:
            continue                     # out of the picture: nothing to count
        qs.append({"id": f"C:{i}", "must": True, "tag": "CONTINUITY",
                   "ask": f"How many {pr.get('name')} are in the picture, and who holds each one, with which body part?",
                   "expect": f"exactly {pr.get('count')} {pr.get('name')}; {pr.get('holder')}: {pr.get('how')}"})
    for i, m in enumerate(beat.get("must_show") or []):
        qs.append({"id": f"S:{i}", "must": True, "tag": "STORY", "ask": "What is happening in the picture?",
                   "expect": m})
    if beat.get("emotion"):
        qs.append({"id": "E", "must": False, "tag": "SHOT", "ask": "What do the faces and bodies express?",
                   "expect": beat["emotion"]})
    if led.get("location"):
        qs.append({"id": "L", "must": False, "tag": "SHOT", "ask": "Where and when does this take place?",
                   "expect": f"{led['location']}, {led.get('time_of_day') or ''}".strip(", ")})
    qs.append({"id": "X", "must": True, "tag": "SHOT", "ask": "Is anything wrong in the picture?",
               "expect": "nothing wrong: no duplicated object, no extra or missing limbs, no hands on "
                         "animals or birds, every creature the right species, no stray people or text"})
    qs.append({"id": "Y", "must": False, "tag": "SHOT", "ask": "What visual style is it?",
               "expect": (st.get("bible") or {}).get("style_lock") or "the film's style"})
    return qs


DESCRIBE_SCHEMA = {"type": "object", "properties": {"description": {"type": "string"}},
                   "required": ["description"]}
DESCRIBE = """Describe this picture literally and completely, as a witness would: every creature and
person (what species each really looks like, its colours and markings), how many of each object
there are, what is holding what WITH WHICH BODY PART, poses, faces, the setting, the time of day,
the visual style. Do not guess at a story. JSON only."""
BATCH = 8                       # 2026-12-06: with 27 questions in one call the model skipped most


async def critique(st: dict, n: int, spec: dict, image_path: str) -> dict:
    """Blind description first (its own call), then the questions in small batches, each with the
    picture and that description; questions left unanswered are asked once more."""
    qs = questions(st, n, spec)
    img = _jpeg(image_path, 1280)
    from app import agent, shotpics
    cards, names = [], []
    for name in sorted({q["card"] for q in qs if q.get("card")}):
        ref_id = ((st.get("characters") or {}).get(name) or {}).get("ref_id")
        r = db.one("SELECT * FROM prod_refs WHERE id=?", (ref_id,)) if ref_id else None
        owner = db.one("SELECT p.user_id FROM projects p JOIN prod_refs r ON r.project_id=p.id WHERE r.id=?",
                       (ref_id,)) if ref_id else None
        card = shotpics.cast_card(agent.load_user(owner["user_id"]), r) if r and owner else None
        if card:
            cards.append(_jpeg(card[1], 640))
            names.append(name)
    card_note = (" " + " ".join(f"Picture {i + 2} is {nm}'s card." for i, nm in enumerate(names))) if names else ""
    desc = (await _ask(DESCRIBE, "Describe the picture.", DESCRIBE_SCHEMA, images=[img],
                       temperature=0.0, num_predict=700)).get("description") or ""
    ans: dict = {}
    todo = list(qs)
    for attempt in range(2):
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            out = await _ask(CRITIC, f"Picture 1 is the frame to check.{card_note}\n"
                             f"YOUR BLIND DESCRIPTION OF PICTURE 1: {desc}\nANSWER EVERY ONE OF THESE "
                             f"{len(chunk)} QUESTIONS BY ITS id (id: question -- expected):\n" + "\n".join(
                                 f"{q['id']}: {q['ask']} -- expected: {q['expect']}" for q in chunk),
                             CRITIC_SCHEMA, images=[img] + cards, temperature=0.0, num_predict=1400)
            for a in out.get("answers") or []:
                if isinstance(a, dict) and a.get("id") in {q["id"] for q in chunk}:
                    ans[a["id"]] = a
        todo = [q for q in qs if q["id"] not in ans]
        if not todo:
            break
    out = {"description": desc}
    failed_parents = {q["id"] for q in qs if q["id"].startswith("P:") and ans.get(q["id"], {}).get("pass") is False}
    res = []
    for q in qs:
        a = ans.get(q["id"])
        if q.get("parent") in failed_parents:
            state = "skipped"                       # the character itself is missing
        elif a is None:
            state = "unanswered"           # not counted as a failure (see `must` below)
        else:
            state = "pass" if a.get("pass") is True else "fail"
        res.append({**q, "state": state, "observed": (a or {}).get("observed", "")[:300]})
    must = [r for r in res if r["must"] and r["state"] in ("pass", "fail")]
    passed = sum(1 for r in must if r["state"] == "pass")
    return {"questions": res, "description": (out.get("description") or "")[:800],
            "must_passed": passed, "must_total": len(must),
            "should_passed": sum(1 for r in res if not r["must"] and r["state"] == "pass"),
            "failed": [f"[{r['tag']}] {r['expect']} -- seen: {r['observed']}" for r in res
                       if r["must"] and r["state"] == "fail"]}


def _rank(v: dict) -> tuple:
    return (v["must_passed"] - v["must_total"], v["should_passed"])


# --------------------------------------------------------------------------- drawing

def _references(pid: str, user, st: dict, n: int, spec: dict, chosen: dict) -> tuple[list, list]:
    """Character cards of the present cast (+ the place card, + the linked earlier frame)."""
    from app import shotpics
    led = ((st.get("ledger") or {}).get("scenes") or {}).get(str(n)) or {}
    names = led.get("present") or [c.get("name") for c in spec.get("characters") or []]
    srcs, labels = [], []
    for r in _refs(pid, ("character",)):
        if r["name"] in names and len(srcs) < 5:
            card = shotpics.cast_card(user, r)
            if card:
                srcs.append((card[0], card[1]))
                labels.append(f"{r['name']}'s reference card")
    for r in _refs(pid, ("location",)):
        if r["image_id"] and r["name"].lower() in (led.get("location") or "").lower() and len(srcs) < 6:
            row = db.one("SELECT path FROM images WHERE id=?", (r["image_id"],))
            if row and row["path"] and Path(row["path"]).exists():
                srcs.append((f"{r['id']}.png", Path(row["path"]).read_bytes()))
                labels.append(f"the place {r['name']} (its look, not its framing)")
    link = int(led.get("links_to") or 0)
    if link and str(link) in chosen and len(srcs) < 7:
        row = db.one("SELECT path FROM images WHERE id=?", (chosen[str(link)],))
        if row and row["path"]:
            srcs.append(("previous.png", Path(row["path"]).read_bytes()))
            labels.append(f"the frame of scene {link}, which this scene continues")
    return srcs, labels


async def _draw(pid: str, user, st: dict, n: int, spec: dict, chosen: dict,
                edit_of: str | None = None, fix: list[str] | None = None) -> str | None:
    from app import editor, images, shotpics
    params = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,)))
    srcs, labels = _references(pid, user, st, n, spec, chosen)
    if edit_of:
        # An identity-safe fix: the picture plus every present character's card, fixing ONLY
        # what failed (the failures name the scene's own facts, never another scene's).
        row = db.one("SELECT path FROM images WHERE id=?", (edit_of,))
        refs = [(nm, b, lab.replace("'s reference card", "")) for (nm, b), lab in zip(srcs, labels)
                if lab.endswith("reference card")][:5]
        ids = await editor.edit_picture(user, Path(row["path"]), "FIX: " + "; ".join(fix or []), 1,
                                        shotpics.IDENTITY_MODEL, refs=refs)
        iid = ids[0] if ids else None
    else:
        say = " ".join(f"Picture {i + 1} is {lab}." for i, lab in enumerate(labels))
        prompt = (say + " " if say else "") + (spec.get("prompt") or "")
        # The production's own picture model when the person set one (⋯ menu), else H3-Image.
        model = editor.default_image_model(pid) or shotpics.IDENTITY_MODEL
        iid = await images.create(user, prompt[:1900], srcs, orientation=params.get("orientation", "portrait"),
                                  model=model, seed=random.randrange(2 ** 31))
    if not iid:
        return None
    row = await images.wait(iid, IMAGE_WAIT_S)
    return iid if row and row["status"] == "succeeded" else None


# --------------------------------------------------------------------------- the run

async def _run(pid: str, user_id: str, only: list[int] | None = None,
               notes: dict[int, str] | None = None) -> None:
    from app import agent, editor
    user = agent.load_user(user_id)
    project = db.one("SELECT * FROM projects WHERE id=?", (pid,))
    st = _state(pid)
    st.update(stage="pre-production", running=True, started=db.now(), error=None, report=None)
    shots = _shots(pid)
    eshots = editor.ordered_shots(pid)
    # Only the shots the crew draws (editor.crew_draws): charts, footage, remakes and fixed
    # cameras' shared or cut frames are made elsewhere, in every format.
    todo = [n for n in range(1, len(shots) + 1) if (not only or n in only)
            and editor.crew_draws(pid, shots[n - 1], eshots)]
    st["todo"] = todo
    _forget_stale(st, pid, shots)
    # Say what the run is waiting for, in the crew's own state (2026-12-07: a crew queued behind a
    # podcast's planner turn saved nothing until it got the card, so get_status showed no job and
    # an outside agent decided the studio's queue was broken and started retrying).
    said = {"t": None}

    def say(text: str) -> None:
        if text != said["t"]:
            said["t"] = text
            _note(pid, st, text)
    say("queued: " + ("waiting for the planner model (another job is using it, e.g. a podcast "
                      "being written); the pictures start as soon as it finishes"
                      if agent._planner_lock.locked() else "starting"))
    turn = agent.GpuTurn(None, say=say, urgent=False)
    _waiting[pid] = list(only) if only else None
    try:
        try:
            await turn.acquire()
        finally:
            _waiting.pop(pid, None)
        await _preproduction(pid, user, st, turn)
        specs = st.setdefault("specs", {})
        for n in todo:
            failed = ((st.get("verdicts") or {}).get(str(n)) or {}).get("failed")
            if str(n) not in specs or (notes and n in notes) or failed:
                # Drawn again after failing: the planner revises from what failed, not the same spec.
                _note(pid, st, f"shot planner: scene {n}")
                specs[str(n)] = await _plan(pid, st, n, shots[n - 1], failures=failed if str(n) in specs else None,
                                            note=(notes or {}).get(n))
                await turn.renew()
        _save(pid, st)
        await turn.release()

        chosen: dict[str, str] = dict(st.get("chosen") or {})
        cands: dict[str, list] = {str(n): [] for n in todo}
        verdicts = st.setdefault("verdicts", {})
        pending = list(todo)
        st["progress"] = {"total": len(todo), "drawn": 0, "checked": 0, "passed": 0}
        for rnd in range(0, MAX_ROUNDS + 1):
            st["progress"].update(drawn=0, checked=0, working_on=len(pending))
            st["stage"], st["round"] = ("drawing" if rnd == 0 else f"fixing (round {rnd})"), rnd
            _note(pid, st, f"{st['stage']}: scenes {pending}")
            new: dict[str, str] = {}
            for n in pending:                                   # in order: links can use earlier frames
                v = verdicts.get(str(n)) or {}
                comp = rnd > 0 and any(t in f for f in v.get("failed", []) for t in ("[CONTINUITY]", "[STORY]"))
                if rnd > 0 and not comp and str(n) in chosen:
                    iid = await _draw(pid, user, st, n, specs[str(n)], chosen,
                                      edit_of=chosen[str(n)], fix=[f.split(" -- seen:")[0] for f in v.get("failed", [])])
                else:
                    iid = await _draw(pid, user, st, n, specs[str(n)], chosen)
                if iid:
                    new[str(n)] = iid
                    if str(n) not in chosen:
                        chosen[str(n)] = iid
                st["progress"]["drawn"] += 1
                _save(pid, st)
            await turn.acquire()
            for n_s, iid in new.items():
                n = int(n_s)
                row = db.one("SELECT path FROM images WHERE id=?", (iid,))
                v = await critique(st, n, specs[n_s], row["path"])
                v["image"] = iid
                cands[n_s].append(v)
                best = max(cands[n_s], key=_rank)
                chosen[n_s] = best["image"]
                verdicts[n_s] = best
                st["progress"]["checked"] += 1
                st["progress"]["passed"] = sum(1 for m in todo if (verdicts.get(str(m)) or {}).get("must_total")
                                               and not verdicts[str(m)].get("failed"))
                _save(pid, st)
                await turn.renew()
            pending = [n for n in todo if verdicts.get(str(n), {}).get("failed")]
            st["chosen"] = chosen
            _save(pid, st)
            if not pending or rnd == MAX_ROUNDS:
                break
            # The Shot Planner revises the spec of scenes whose story/props/composition failed.
            for n in pending:
                v = verdicts[str(n)]
                if any(t in f for f in v["failed"] for t in ("[CONTINUITY]", "[STORY]")):
                    _note(pid, st, f"shot planner: revising scene {n}")
                    specs[str(n)] = await _plan(pid, st, n, shots[n - 1], failures=v["failed"])
                    await turn.renew()
            await turn.release()
        await turn.release()

        # Results go in place, verdicts where the review and the editor read them.
        for n in todo:
            n_s, shot = str(n), shots[n - 1]
            if n_s not in chosen:
                continue
            editor.set_picture(project, user, shot["id"], chosen[n_s])
            v = verdicts.get(n_s) or {}
            o = _jl(db.one("SELECT opts FROM shots WHERE id=?", (shot["id"],))["opts"], {})
            total = max(1, v.get("must_total", 1))
            o.setdefault("_review", {})[chosen[n_s]] = {
                "score": round(10 * v.get("must_passed", 0) / total, 1), "fails": v.get("failed", [])[:5],
                "fix": "", "at": db.now()}
            if v.get("failed"):
                o["_needs_help"] = {"image": chosen[n_s], "fails": v["failed"][:5], "at": db.now()}
            else:
                o.pop("_needs_help", None)
            db.run("UPDATE shots SET opts=? WHERE id=?", (json.dumps(o), shot["id"]))
        st["report"] = report(st, todo)
        st.update(stage="done", running=False, finished=db.now())
        _note(pid, st, f"done: {st['report']['summary']}")
    except asyncio.CancelledError:
        if _shutting_down:
            # A restart, not the person's Stop: keep it marked running so resume_all() picks
            # it up (2026-12-07: every restart had been saving "stopped by you" and the
            # crew never came back).
            st.update(running=True, todo=todo, message="interrupted by a studio restart; resumes when it is back")
        else:
            st.update(stage="stopped", running=False, message="stopped by you")
        _save(pid, st)
        raise
    except Exception as exc:                                   # noqa: BLE001
        log.exception("crew run for %s failed", pid)
        st.update(stage="failed", running=False, error=str(exc)[:300])
        _save(pid, st)
    finally:
        await turn.release()


def report(st: dict, todo: list[int]) -> dict:
    """Compact numbers for whoever asks (the person, an outside agent, a developer)."""
    rows, ok = [], 0
    for n in todo:
        v = (st.get("verdicts") or {}).get(str(n)) or {}
        good = not v.get("failed")
        ok += good
        rows.append({"scene": n, "must": f"{v.get('must_passed', 0)}/{v.get('must_total', 0)}",
                     "ok": good, **({"failed": v["failed"][:3]} if v.get("failed") else {})})
    return {"summary": f"{ok}/{len(todo)} scenes pass every must-check", "scenes": rows,
            "story_issues": st.get("story_issues") or []}


def _queue(pid: str) -> dict:
    return db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,))).get("_crew_queue") or {}


def _set_queue(pid: str, q: dict | None) -> None:
    p = db.params_of(db.one("SELECT * FROM projects WHERE id=?", (pid,)))
    if q:
        p["_crew_queue"] = q
    else:
        p.pop("_crew_queue", None)
    db.set_params(pid, p)


def start(pid: str, user_id: str, only: list[int] | None = None, notes: dict[int, str] | None = None) -> bool:
    """Run the crew on these scenes. While a run is going, the request is QUEUED and runs right
    after it (2026-12-06: a second "draw" during a run used to be dropped)."""
    t = _tasks.get(pid)
    if t is not None and not t.done():
        # A run that has not reached the planner yet reads every scene fresh when it starts, so
        # asking again for scenes it already covers (no notes) is the same job: queuing it drew
        # them all twice (2026-12-07: ChatGPT's "retry" while Episode 5 waited behind a podcast).
        w = _waiting.get(pid, False)
        if w is not False and not notes and (w is None or (only and set(only) <= set(w))):
            log.info("%s crew: already waiting to draw %s; not queued again", pid, "all" if w is None else w)
            return False
        q = _queue(pid)
        q["user"] = user_id
        q["only"] = None if only is None or q.get("all") else sorted(set(q.get("only") or []) | set(only))
        q["all"] = q.get("all") or only is None
        q["notes"] = {**(q.get("notes") or {}), **{str(k): v for k, v in (notes or {}).items()}}
        _set_queue(pid, q)
        log.info("%s crew: busy; queued %s", pid, "all" if q["all"] else q["only"])
        return False
    _tasks[pid] = asyncio.create_task(_run(pid, user_id, only, notes))
    _tasks[pid].add_done_callback(lambda _t, pid=pid: _drain(pid))
    return True


_waiting: dict[str, list[int] | None] = {}   # runs still waiting for the planner: scenes (None = all)


_shutting_down = False


def shutdown() -> None:
    """Called at shutdown before tasks are cancelled: runs stay resumable, queues stay queued."""
    global _shutting_down
    _shutting_down = True


def _drain(pid: str) -> None:
    if _shutting_down:
        return                                   # the queue stays saved; resume_all() drains it
    q = _queue(pid)
    if not q:
        return
    _set_queue(pid, None)
    start(pid, q["user"], None if q.get("all") else q.get("only"),
          {int(k): v for k, v in (q.get("notes") or {}).items()} or None)


def stop(pid: str) -> bool:
    """The person's Stop: the run ends now (finished pictures already placed stay), the queue
    is dropped, and a restart does not resume it."""
    _set_queue(pid, None)
    t = _tasks.get(pid)
    st = _state(pid)
    was = bool((t and not t.done()) or st.get("running"))
    if t and not t.done():
        t.cancel()
    if st.get("running"):
        st.update(stage="stopped", running=False, message="stopped by you")
        _save(pid, st)
    return was


def status(pid: str) -> dict:
    st = _state(pid)
    t = _tasks.get(pid)
    return {"stage": st.get("stage", "not started"), "message": st.get("message", ""),
            "running": bool(t and not t.done()), "round": st.get("round"),
            **({"report": st["report"]} if st.get("report") else {}),
            **({"error": st["error"]} if st.get("error") else {})}


def resume_all() -> None:
    """After a restart: crews that were running start again (artifacts are kept)."""
    for p in db.query("SELECT id, user_id, params_json FROM projects WHERE params_json LIKE '%_crew%'"):
        st = (_jl(p["params_json"], {}) or {}).get("_crew") or {}
        if st.get("running"):
            log.info("resuming the crew of %s", p["id"])
            start(p["id"], p["user_id"], st.get("todo") or None)
        elif (_jl(p["params_json"], {}) or {}).get("_crew_queue"):
            _drain(p["id"])
