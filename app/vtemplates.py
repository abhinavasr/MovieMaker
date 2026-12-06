"""Templates: a style layer over a finished footage cut (2026-12-01).

The user: "templates (something like what TikTok has done)", then "since we have a strong local
LLM, help it define unique templates ... with things like blur, zap ... mostly rendering once our
LLM has done a cut, then different templates over the same video to reduce GPU ... and generate
new templates based on what's trending", "be extra cautious of UI/UX intuitiveness".

Design (research 2026-12-01: CapCut/velocity guides, editors' practice):
- The CUT (moments, order, beat timing, captions, music) is made once by the thinking model and
  the GPU. A TEMPLATE is rules tied to the music -- what happens on every beat, on downbeats, at a
  new section, on the drop -- scaled by each section's energy, plus a colour grade, text style,
  overlays and sound effects. It has no timeline of its own, so one template fits any cut, and
  switching templates is a CPU re-render (each shot cached per template).
- A template is DATA in a small vocabulary with bounded values. The thinking model may write
  new ones; the renderer owns every ffmpeg filter, and expand()+lint() enforce the blending rules
  (intensity follows energy, at most one accent per beat and two effects at once, flashes <= 3/s,
  one effect family) whatever the template asks for.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path

log = logging.getLogger("studio.vtemplates")

# =========================================================================== vocabulary

ACCENTS = {
    # name: (what it looks like, families it belongs to, how long it lasts in s)
    "flash": ("the frame blows out to white for a moment", {"punchy", "playful", "glitch"}, 0.12),
    "punch": ("a quick zoom-in snap on the beat", {"punchy", "playful", "cinematic", "clean"}, 0.28),
    "shake": ("a short camera shake that dies away", {"punchy", "glitch", "playful"}, 0.45),
    "rgb": ("red and blue fringes split apart", {"glitch", "retro", "punchy"}, 0.12),
    "zap": ("an electric hit: colour split, flash and a colour flip", {"glitch", "punchy"}, 0.1),
    "glitch": ("bands of the picture jump sideways with noise", {"glitch", "retro"}, 0.14),
    "strobe": ("rapid bright flicker (drops only)", {"punchy", "glitch"}, 0.5),
    "bw": ("the picture goes black and white for a beat", {"cinematic", "punchy", "soft", "glitch"}, 0.45),
    "satpop": ("colours burst stronger for a moment", {"playful", "punchy", "clean"}, 0.2),
    "pulse": ("a gentle zoom breath on the beat", {"clean", "soft", "playful", "cinematic", "punchy"}, 0.22),
    "vpulse": ("the edges darken for a beat", {"cinematic", "soft", "retro"}, 0.3),
    "blur": ("a soft focus pulse", {"soft", "cinematic"}, 0.25),
    "freeze": ("the last moment of the shot holds still", {"punchy", "cinematic", "playful"}, 0.5),
    "ramp": ("speed ramp: slow, then racing into the cut", {"punchy", "glitch"}, 0.0),
}
TRANSITIONS = {
    "cut": "a straight cut",
    "flash": "a white flash across the cut",
    "flash_soft": "a slow soft white fade",
    "dip": "a quick dip to black",
    "punch": "the next shot snaps in with a zoom",
    "pull": "the shot pulls back as it leaves",
    "whip_left": "a fast blurred swipe to the left",
    "whip_right": "a fast blurred swipe to the right",
    "glitch": "a glitch burst across the cut",
    "blur": "the shot blurs out and the next sharpens in",
    "shake": "the next shot lands with a shake",
}
GRADES = {
    "natural": "eq=contrast=1.04:saturation=1.06",
    "vivid": "eq=contrast=1.12:saturation=1.28,unsharp=5:5:0.4",
    "teal_orange": "colorbalance=rs=-0.06:gs=-0.01:bs=0.07:rh=0.07:gh=0.01:bh=-0.06,eq=contrast=1.08:saturation=0.9",
    "warm_film": "colorbalance=rs=0.07:gs=0.02:bs=-0.08:rm=0.05:bm=-0.05,eq=saturation=0.8:contrast=0.92:brightness=0.02,curves=all='0/0.07 1/0.93'",
    "soft_pastel": "eq=brightness=0.03:contrast=0.92:saturation=0.9",
    "chill": "eq=contrast=0.95:saturation=0.9:gamma=1.03,colorbalance=rm=0.03:bm=-0.02",
    "bright_pop": "eq=saturation=1.35:contrast=1.06:brightness=0.02",
    "clean": "eq=contrast=1.05:saturation=1.05,unsharp=5:5:0.3",
    "bold_sky": "eq=contrast=1.14:saturation=1.12,colorbalance=bs=0.04:rh=0.03:bh=-0.03",
    "appetising": "eq=saturation=1.2:contrast=1.06:brightness=0.015,colorbalance=rm=0.04:gm=0.01:bm=-0.04",
    "bw": "hue=s=0,eq=contrast=1.15",
    "cold": "colorbalance=rs=-0.05:bs=0.08:rm=-0.03:bm=0.05,eq=saturation=0.9:contrast=1.06",
    "neon": "eq=saturation=1.45:contrast=1.12,colorbalance=rs=0.06:bs=0.1:gs=-0.04",
    "sepia": "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131,eq=contrast=1.05",
    "faded": "eq=contrast=0.88:saturation=0.75:brightness=0.03,curves=all='0/0.1 1/0.92'",
}
FONTS = ["Poppins", "Poppins SemiBold", "Poppins ExtraBold", "Anton", "Bebas Neue", "Special Elite",
         "Great Vibes", "Luckiest Guy", "DM Serif Display"]
FAMILIES = ["clean", "soft", "punchy", "glitch", "retro", "cinematic", "playful"]
ON = ["beat", "downbeat", "section", "drop", "first", "last"]
ENERGY = ["low", "mid", "high", "any"]
TEXT_ANIMS = ["pop", "fade", "slide", "typewriter"]
BORDERS = ["none", "white", "polaroid", "film"]

# Blending rules (research): accents per second by energy, flashes, concurrency.
RATE_CAP = {"low": 0.6, "mid": 1.5, "high": 2.5}
FLASH_CAP = 3.0                         # per second (also a photosensitivity limit)
BRIGHT = {"flash", "strobe", "zap"}

# =========================================================================== built-ins

def _t(key, name, tagline, family, grade, rules, trans, *, overlays=None, text=None, sfx=True,
       music="", pace=None, fade=(0.0, 0.6), tags=()):
    return {"id": key, "name": name, "tagline": tagline, "family": family, "grade": grade,
            "rules": rules, "transitions": trans, "overlays": overlays or {},
            "text": {"font": "Poppins SemiBold", "title_font": "Poppins ExtraBold", "case": "as_is",
                     "anim": "pop", "accent": "FFFFFF", **(text or {})},
            "sfx": sfx, "music": music, "pace": pace, "fade": list(fade), "tags": list(tags),
            "builtin": True, "version": 1}


def R(on, do, energy="any", every=1, strength=0.6):
    return {"on": on, "do": do, "energy": energy, "every": every, "strength": strength}


def T(low="cut", mid="cut", high="cut", section="cut", drop="cut"):
    return {"low": low, "mid": mid, "high": high, "section": section, "drop": drop}


BUILTINS = [
    # The ten looks of the footage cut (cutkinds.THEMES), now templates with an effect program.
    _t("natural", "Natural", "true colour, clean cuts", "clean", "natural",
       [R("drop", "pulse", "high", strength=0.4)], T(), sfx=False, music="uplifting modern pop, warm",
       fade=(0.3, 1.0), tags=["calm", "any"]),
    _t("energetic", "Energetic", "a cut on every beat, punchy colour", "punchy", "vivid",
       [R("downbeat", "punch", "high"), R("drop", "flash", "high", strength=0.9), R("drop", "shake", "high"),
        R("downbeat", "pulse", "mid", every=2, strength=0.4)],
       T(mid="punch", high="flash", section="flash", drop="flash"),
       text={"title_font": "Anton", "font": "Poppins ExtraBold", "case": "upper", "accent": "FFE14D"},
       music="driving energetic electronic pop, punchy drums, big drop", pace="energetic", fade=(0, 0.4),
       tags=["high energy", "party", "sport"]),
    _t("cinematic", "Cinematic", "slow, wide, film colour", "cinematic", "teal_orange",
       [R("section", "vpulse", "any", strength=0.5), R("drop", "punch", "high", strength=0.5)],
       T(section="dip", drop="dip"), overlays={"letterbox": True, "vignette": 0.5},
       text={"title_font": "Bebas Neue", "font": "Poppins", "case": "upper", "accent": "E8C987"},
       music="cinematic orchestral build, emotional strings and big drums", pace="calm", fade=(0.8, 1.6),
       tags=["story", "travel", "calm"]),
    _t("nostalgic", "Nostalgic", "warm, faded, film grain", "retro", "warm_film",
       [R("section", "vpulse", "any", strength=0.5)], T(section="dip", drop="flash_soft"),
       overlays={"grain": 0.6, "vignette": 0.6, "datestamp": True},
       text={"title_font": "Special Elite", "font": "Special Elite", "accent": "F2D29B"},
       music="warm nostalgic lo-fi indie, soft guitar, tape warmth", pace="calm", fade=(0.6, 1.4),
       tags=["memories", "family", "calm"]),
    _t("dreamy", "Dreamy", "soft light, gentle white fades", "soft", "soft_pastel",
       [R("section", "blur", "any", strength=0.5)], T(section="flash_soft", drop="flash_soft"),
       overlays={"glow": 0.3}, text={"title_font": "Great Vibes", "font": "Poppins", "anim": "fade"},
       music="romantic piano and soft strings, gentle and warm", pace="calm", fade=(0.8, 1.6),
       tags=["wedding", "romantic", "calm"]),
    _t("chill", "Chill", "relaxed, soft tones", "soft", "chill",
       [R("downbeat", "pulse", "mid", every=4, strength=0.3)], T(section="dip"),
       text={"title_font": "Poppins", "font": "Poppins", "case": "lower", "anim": "fade"},
       music="chill lo-fi hip hop, mellow keys, soft beat", pace="upbeat", fade=(0.5, 1.2), sfx=False,
       tags=["calm", "everyday"]),
    _t("fun", "Fun", "bright, bouncy, playful", "playful", "bright_pop",
       [R("downbeat", "pulse", "mid"), R("downbeat", "satpop", "high", every=2), R("drop", "punch", "high")],
       T(mid="punch", high="punch", section="punch", drop="flash"),
       text={"title_font": "Luckiest Guy", "font": "Poppins ExtraBold", "accent": "FF5DA2"},
       music="happy upbeat pop, ukulele, claps and whistles", pace="upbeat", fade=(0, 0.6),
       tags=["party", "kids", "birthday"]),
    _t("clean", "Clean", "true colour, crisp text", "clean", "clean",
       [R("downbeat", "pulse", "high", every=2, strength=0.35)], T(section="punch", drop="punch"),
       text={"title_font": "Poppins ExtraBold", "font": "Poppins SemiBold"},
       music="modern minimal pop, light confident beat", pace="upbeat", tags=["product", "business"]),
    _t("adventure", "Adventure", "bold skies, big moments", "cinematic", "bold_sky",
       [R("drop", "punch", "high"), R("downbeat", "pulse", "high", every=2, strength=0.4)],
       T(section="whip_left", drop="whip_right"), overlays={"vignette": 0.4},
       text={"title_font": "Bebas Neue", "font": "Poppins SemiBold", "case": "upper", "accent": "FFD166"},
       music="uplifting anthemic indie folk, stomps and claps, building", pace="upbeat", fade=(0.4, 1.4),
       tags=["travel", "outdoors"]),
    _t("fresh", "Fresh", "warm, appetising colour", "clean", "appetising",
       [R("downbeat", "pulse", "mid", every=2, strength=0.35)], T(section="punch"),
       text={"title_font": "Poppins ExtraBold", "font": "Poppins ExtraBold", "accent": "FFB347"},
       music="light playful acoustic, upbeat kitchen groove", pace="upbeat", tags=["food", "recipe"]),
    # New: the archetypes people know from short-video apps.
    _t("velocity", "Velocity", "slow-fast speed ramps, flash on every hit", "punchy", "vivid",
       [R("downbeat", "ramp", "high"), R("downbeat", "flash", "high", every=2, strength=0.8),
        R("drop", "shake", "high", strength=0.8), R("downbeat", "punch", "mid", every=2)],
       T(mid="punch", high="flash", section="whip_right", drop="flash"),
       text={"title_font": "Anton", "font": "Poppins ExtraBold", "case": "upper"},
       music="hard phonk-style beat, cowbell, heavy bass drops", pace="energetic", fade=(0, 0.3),
       tags=["high energy", "sport", "cars"]),
    _t("glitch_drop", "Glitch drop", "glitches and colour splits on the drop", "glitch", "cold",
       [R("downbeat", "rgb", "mid", every=2), R("downbeat", "glitch", "high"), R("drop", "zap", "high"),
        R("section", "bw", "mid", strength=0.6)],
       T(mid="cut", high="glitch", section="glitch", drop="glitch"),
       text={"title_font": "Anton", "font": "Poppins SemiBold", "case": "upper", "accent": "7CF7FF"},
       music="dark electronic beat with glitchy drop", pace="energetic", fade=(0, 0.3),
       tags=["high energy", "night", "tech"]),
    _t("zap", "Electric zap", "electric hits and punches on the beat", "punchy", "neon",
       [R("downbeat", "zap", "high"), R("downbeat", "punch", "mid", every=2), R("drop", "shake", "high")],
       T(mid="punch", high="flash", section="glitch", drop="flash"),
       text={"title_font": "Anton", "font": "Poppins ExtraBold", "case": "upper", "accent": "B48CFF"},
       music="energetic electro beat, synth stabs", pace="energetic", fade=(0, 0.3),
       tags=["high energy", "party", "night"]),
    _t("punch_zoom", "Punch zoom", "every cut lands with a zoom snap", "punchy", "clean",
       [R("downbeat", "punch", "any"), R("drop", "flash", "high", strength=0.7)],
       T(low="punch", mid="punch", high="punch", section="punch", drop="flash"),
       text={"title_font": "Poppins ExtraBold", "font": "Poppins SemiBold"},
       music="upbeat pop with strong kick", pace="upbeat", tags=["any", "product"]),
    _t("photo_dump", "Photo dump", "white frames, grain, a beat per picture", "soft", "warm_film",
       [R("beat", "pulse", "any", every=2, strength=0.3)], T(section="flash_soft"),
       overlays={"grain": 0.5, "border": "white"},
       text={"title_font": "Poppins", "font": "Poppins", "case": "lower", "anim": "typewriter"},
       music="dreamy indie pop, soft drums", pace="upbeat", tags=["photos", "memories", "friends"]),
    _t("aesthetic", "Aesthetic slow", "soft, slow, grain and letterbox", "soft", "faded",
       [R("section", "blur", "any", strength=0.4)], T(section="dip", drop="flash_soft"),
       overlays={"grain": 0.5, "letterbox": True},
       text={"title_font": "DM Serif Display", "font": "Poppins", "case": "lower", "anim": "fade"},
       music="slow ambient piano with soft pads", pace="calm", fade=(0.8, 1.6), tags=["calm", "aesthetic"]),
    _t("y2k_vhs", "Y2K / VHS", "camcorder colour, scanlines, date stamp", "retro", "faded",
       [R("downbeat", "rgb", "high", every=2), R("section", "glitch", "any")],
       T(section="glitch", drop="glitch"), overlays={"vhs": True, "datestamp": True, "grain": 0.6},
       text={"title_font": "Special Elite", "font": "Special Elite", "case": "upper", "accent": "F7F7F7"},
       music="2000s pop-punk inspired upbeat guitar track", pace="upbeat", tags=["retro", "party", "friends"]),
    _t("travel_recap", "Travel recap", "whip pans between places, warm colour", "cinematic", "bold_sky",
       [R("drop", "punch", "high"), R("downbeat", "pulse", "mid", every=2, strength=0.35)],
       T(section="whip_left", drop="whip_right", high="whip_right"), overlays={"vignette": 0.3},
       text={"title_font": "Bebas Neue", "font": "Poppins SemiBold", "case": "upper", "accent": "FFD166"},
       music="sunny upbeat travel indie pop", pace="upbeat", tags=["travel"]),
    _t("neon_night", "Neon night", "saturated neon colour, glow, punches", "punchy", "neon",
       [R("downbeat", "punch", "high"), R("downbeat", "satpop", "mid", every=2)],
       T(section="flash", drop="flash"), overlays={"glow": 0.35, "vignette": 0.4},
       text={"title_font": "Anton", "font": "Poppins SemiBold", "case": "upper", "accent": "FF4FD8"},
       music="synthwave night drive", pace="upbeat", tags=["night", "party", "city"]),
    _t("bw_drama", "Black & white drama", "monochrome, hard cuts, slow pushes", "cinematic", "bw",
       [R("drop", "punch", "high", strength=0.5), R("section", "vpulse", "any")],
       T(section="dip", drop="dip"), overlays={"grain": 0.5, "letterbox": True},
       text={"title_font": "Bebas Neue", "font": "Poppins", "case": "upper"},
       music="dramatic cinematic piano and cello", pace="calm", fade=(0.6, 1.6), tags=["story", "drama"]),
    _t("party_strobe", "Party strobe", "strobes and shakes on the drop", "punchy", "vivid",
       [R("drop", "strobe", "high"), R("downbeat", "shake", "high", every=2), R("downbeat", "flash", "mid", every=4)],
       T(high="flash", section="flash", drop="flash"),
       text={"title_font": "Luckiest Guy", "font": "Poppins ExtraBold", "case": "upper", "accent": "FFE14D"},
       music="big room EDM with a huge drop", pace="energetic", fade=(0, 0.3), tags=["party", "high energy"]),
    _t("mini_vlog", "Mini vlog", "light colour, simple cuts, clear captions", "clean", "natural",
       [R("section", "pulse", "any", strength=0.3)], T(section="cut"),
       text={"title_font": "Poppins ExtraBold", "font": "Poppins SemiBold", "case": "lower"},
       music="light acoustic vlog background", pace="upbeat", sfx=False, tags=["everyday", "vlog", "talking"]),
]
BUILTIN = {t["id"]: t for t in BUILTINS}

# Gallery groups (the person browses by feel, not by effect names).
GROUPS = [("Calm & clean", {"natural", "chill", "clean", "fresh", "mini_vlog", "aesthetic"}),
          ("Story & cinematic", {"cinematic", "dreamy", "adventure", "travel_recap", "bw_drama"}),
          ("Retro", {"nostalgic", "photo_dump", "y2k_vhs"}),
          ("High energy", {"energetic", "velocity", "glitch_drop", "zap", "punch_zoom", "neon_night",
                           "party_strobe", "fun"})]


def effect_chips(t: dict) -> list[str]:
    """Plain words for what a template does, shown on its card."""
    names = {"flash": "flash", "punch": "zoom punch", "shake": "shake", "rgb": "colour split",
             "zap": "zap", "glitch": "glitch", "strobe": "strobe", "bw": "B&W hits", "satpop": "colour pops",
             "pulse": "beat pulse", "vpulse": "vignette", "blur": "soft blur", "freeze": "freeze",
             "ramp": "speed ramps"}
    out = []
    for r in t.get("rules") or []:
        w = names.get(r.get("do"))
        if w and w not in out:
            out.append(w)
    ov = t.get("overlays") or {}
    for k, w in (("vhs", "VHS"), ("grain", "grain"), ("letterbox", "letterbox"), ("glow", "glow")):
        if ov.get(k) and w not in out:
            out.append(w)
    for tr in set((t.get("transitions") or {}).values()):
        w = {"whip_left": "whip pans", "whip_right": "whip pans", "flash_soft": "soft fades", "dip": "dips"}.get(tr)
        if w and w not in out:
            out.append(w)
    return out[:5]


# =========================================================================== validation

def _hex(v, default="FFFFFF"):
    v = str(v or "").strip().lstrip("#").upper()
    return v if re.fullmatch(r"[0-9A-F]{6}", v) else default


def _num(v, lo, hi, default):
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return default


def clean(t: dict, *, keep_id: bool = False) -> tuple[dict, list[str]]:
    """Any template (a model's draft included) -> a valid one, with what was changed."""
    fixes = []
    t = t if isinstance(t, dict) else {}
    fam = t.get("family") if t.get("family") in FAMILIES else "clean"
    if fam != t.get("family"):
        fixes.append(f"family -> {fam}")
    rules = []
    for r in (t.get("rules") or [])[:8]:
        if not isinstance(r, dict) or r.get("do") not in ACCENTS or r.get("on") not in ON:
            fixes.append(f"dropped rule {json.dumps(r)[:60]}")
            continue
        if fam not in ACCENTS[r["do"]][1]:
            fixes.append(f"dropped {r['do']} (not in the {fam} family)")
            continue
        rules.append({"on": r["on"], "do": r["do"],
                      "energy": r.get("energy") if r.get("energy") in ENERGY else "any",
                      "every": int(_num(r.get("every"), 1, 8, 1)),
                      "strength": round(_num(r.get("strength"), 0.1, 1.0, 0.6), 2)})
    if any(r["do"] == "strobe" and r["on"] != "drop" for r in rules):
        rules = [r for r in rules if not (r["do"] == "strobe" and r["on"] != "drop")]
        fixes.append("strobe only on the drop")
    tr = t.get("transitions") if isinstance(t.get("transitions"), dict) else {}
    trans = {k: (tr.get(k) if tr.get(k) in TRANSITIONS else "cut") for k in ("low", "mid", "high", "section", "drop")}
    if trans["low"] not in ("cut", "dip", "flash_soft", "blur", "punch"):
        fixes.append(f"calm parts get a calm transition, not {trans['low']}")
        trans["low"] = "cut"
    ov = t.get("overlays") if isinstance(t.get("overlays"), dict) else {}
    overlays = {"grain": round(_num(ov.get("grain"), 0, 1, 0), 2), "vignette": round(_num(ov.get("vignette"), 0, 1, 0), 2),
                "glow": round(_num(ov.get("glow"), 0, 0.5, 0), 2), "vhs": bool(ov.get("vhs")),
                "letterbox": bool(ov.get("letterbox")), "datestamp": bool(ov.get("datestamp")),
                "border": ov.get("border") if ov.get("border") in BORDERS else "none"}
    tx = t.get("text") if isinstance(t.get("text"), dict) else {}
    text = {"font": tx.get("font") if tx.get("font") in FONTS else "Poppins SemiBold",
            "title_font": tx.get("title_font") if tx.get("title_font") in FONTS else "Poppins ExtraBold",
            "case": tx.get("case") if tx.get("case") in ("upper", "lower", "as_is") else "as_is",
            "anim": tx.get("anim") if tx.get("anim") in TEXT_ANIMS else "pop",
            "accent": _hex(tx.get("accent"))}
    grade = t.get("grade") if t.get("grade") in GRADES else "natural"
    fade = t.get("fade") if isinstance(t.get("fade"), list) and len(t.get("fade")) == 2 else [0.0, 0.6]
    out = {"id": t.get("id") if keep_id and t.get("id") else None,
           "name": re.sub(r"\s+", " ", str(t.get("name") or "My template"))[:40],
           "tagline": re.sub(r"\s+", " ", str(t.get("tagline") or ""))[:80],
           "family": fam, "grade": grade, "rules": rules, "transitions": trans, "overlays": overlays,
           "text": text, "sfx": bool(t.get("sfx", True)), "music": str(t.get("music") or "")[:200],
           "pace": t.get("pace") if t.get("pace") in ("calm", "upbeat", "energetic") else None,
           "fade": [round(_num(fade[0], 0, 1.5, 0), 2), round(_num(fade[1], 0, 2.5, 0.6), 2)],
           "tags": [str(x)[:20] for x in (t.get("tags") or [])][:5],
           "builtin": bool(t.get("builtin")), "version": int(_num(t.get("version"), 1, 999, 1))}
    return out, fixes


def theme_dict(t: dict) -> dict:
    """The caption side of a template, in the shape cutkinds.ass_for_shot reads."""
    tx = t.get("text") or {}
    title = tx.get("title_font", "Poppins ExtraBold")
    return {"key": t.get("id") or "custom", "name": t.get("name"), "grade": GRADES.get(t.get("grade"), ""),
            "title_font": title, "font": tx.get("font", "Poppins SemiBold"),
            "upper": tx.get("case") == "upper", "lower": tx.get("case") == "lower",
            "accent": tx.get("accent", "FFFFFF"), "anim": tx.get("anim", "pop"),
            "spacing": 6 if title in ("Bebas Neue",) else 0,
            "title_scale": 1.5 if title == "Great Vibes" else 1.0,
            "music": t.get("music") or "", "pace": t.get("pace"), "fade": tuple(t.get("fade") or (0, 0.6)),
            "tin": "cut", "part_tin": (t.get("transitions") or {}).get("section", "cut"),
            "datestamp": bool((t.get("overlays") or {}).get("datestamp"))}


def digest(t: dict) -> str:
    keep = {k: t.get(k) for k in ("family", "grade", "rules", "transitions", "overlays", "text", "fade", "version")}
    return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:10]


# =========================================================================== expansion (the rules -> events)

def _level(e: float) -> str:
    return "low" if e < 0.34 else "mid" if e < 0.67 else "high"


def music_map(sections: list[dict], film: float) -> tuple[list[dict], list[float]]:
    """Sections with their level, and the drops (a section that jumps up into high energy)."""
    secs = [s for s in (sections or []) if s["end"] > s["start"] and s["start"] < film] or \
        [{"start": 0.0, "end": film, "energy": 0.5}]
    # Levels are judged within THIS song: the measured energy of a whole pop song can sit at
    # 0.43-0.48 throughout (2026-12-01 montage), which left every part "mid" and the high-energy
    # templates with nothing to do. The loudest part of a song is its high part.
    es = [float(s.get("energy", 0.5)) for s in secs]
    lo, hi = min(es), max(es)
    for s in secs:
        e = float(s.get("energy", 0.5))
        rel = (e - lo) / (hi - lo) if hi - lo > 0.08 else 0.5
        s["level"] = "high" if rel >= 0.67 and e >= 0.3 else "low" if rel <= 0.33 and e < 0.5 else _level(e) \
            if hi - lo <= 0.08 else "mid"
    if not any(s["level"] == "high" for s in secs) and hi >= 0.35 and film > 8:
        top = max(secs, key=lambda s: s.get("energy", 0.5))
        top["level"] = "high"
    drops = []
    for i, s in enumerate(secs):
        if s["level"] == "high" and s["start"] > 0.5 and (i == 0 or secs[i - 1]["level"] != "high"):
            drops.append(s["start"])        # where the song steps up into its high part
    if not drops and secs:
        top = max(secs, key=lambda s: s["energy"])
        if top["level"] == "high" and top["start"] > 0.5:
            drops.append(top["start"])
    return secs, drops


def expand(t: dict, shots: list[dict], beats: list[float], downbeats: list[float],
           sections: list[dict]) -> tuple[dict, list[dict], dict]:
    """The template on this cut: {shot_id: {"fx": [...], "tin", "tout"}}, sound effects (film
    time) and a lint report. `shots`: ordered [{id, start, seconds, talk, scene}]."""
    film = shots[-1]["start"] + shots[-1]["seconds"] if shots else 0.0
    secs, drops = music_map(sections, film)
    beats = [b for b in beats if 0 < b < film - 0.15]
    downbeats = [b for b in downbeats if 0 < b < film - 0.15] or beats[::4]
    sec_starts = [s["start"] for s in secs[1:]]

    def level_at(x):
        for s in secs:
            if s["start"] - 0.01 <= x < s["end"]:
                return s["level"]
        return secs[-1]["level"]

    def shot_at(x):
        for sh in shots:
            if sh["start"] - 0.01 <= x < sh["start"] + sh["seconds"]:
                return sh
        return None

    events = []
    for r in t.get("rules") or []:
        times = {"beat": beats, "downbeat": downbeats, "section": sec_starts, "drop": drops,
                 "first": [0.05], "last": [max(0.0, film - 0.6)]}[r["on"]]
        times = [x for x in times if r["energy"] == "any" or level_at(x) == r["energy"]]
        times = times[::max(1, r["every"])]
        for x in times:
            events.append({"t": round(x, 3), "do": r["do"], "s": r["strength"], "level": level_at(x),
                           "drop": any(abs(x - d) < 0.05 for d in drops)})
    report = {"asked": len(events)}
    # ---- lint: the blending rules, whatever the template asked for
    kept: list[dict] = []
    events.sort(key=lambda e: (e["t"], -e["s"]))
    for e in events:
        sh = shot_at(e["t"])
        if sh is None or sh.get("talk"):
            continue                     # someone talking stays clean and readable
        if e["do"] == "freeze" and not (e["drop"] or e["t"] >= film - 0.7):
            continue
        same = [k for k in kept if abs(k["t"] - e["t"]) < 0.2]
        if same and not e["drop"]:
            continue                     # one accent per beat
        if e["drop"] and len(same) >= 3:
            continue                     # the drop hit: up to three together
        kept.append(e)
    # rate caps per level, and the flash cap
    final = []
    for e in kept:
        window = [k for k in final if e["t"] - 1.0 < k["t"] <= e["t"]]
        if len(window) >= RATE_CAP[e["level"]] + (1 if e["drop"] else 0):
            continue
        if e["do"] in BRIGHT and sum(1 for k in window if k["do"] in BRIGHT) >= FLASH_CAP - 1:
            continue
        final.append(e)
    report.update(kept=len(final), dropped=len(events) - len(final))
    # ---- per shot
    tr = t.get("transitions") or {}
    plan: dict[str, dict] = {}
    for k, sh in enumerate(shots):
        p = {"fx": [], "tin": "cut", "tout": "cut"}
        for e in final:
            if sh["start"] - 0.01 <= e["t"] < sh["start"] + sh["seconds"]:
                p["fx"].append({"do": e["do"], "at": round(max(0.0, e["t"] - sh["start"]), 3), "s": e["s"]})
        if k > 0:
            b = sh["start"]
            if any(abs(b - d) < 0.25 for d in drops):
                kind = tr.get("drop", "cut")
            elif any(abs(b - s) < 0.25 for s in sec_starts) or shots[k - 1].get("scene") != sh.get("scene"):
                kind = tr.get("section", "cut")
            else:
                # Inside a part only cuts on a downbeat get the transition (transitioning every
                # cut is the cheap look; research 2026-12-01).
                on_down = any(abs(b - d) < 0.09 for d in downbeats)
                kind = tr.get(level_at(b), "cut") if on_down else "cut"
            if sh.get("talk") or shots[k - 1].get("talk"):
                kind = "cut" if kind not in ("dip", "flash_soft") else kind
            p["tin"] = kind
            plan[shots[k - 1]["id"]]["tout"] = kind
        plan[sh["id"]] = p
    # ---- sound effects (film time): a whoosh just before section changes, a hit on the drop,
    # a zap on zaps.
    sfx = []
    if t.get("sfx"):
        for k, sh in enumerate(shots[1:], 1):
            kind = plan[sh["id"]]["tin"]
            if kind in ("whip_left", "whip_right", "glitch", "flash", "punch") and \
                    (any(abs(sh["start"] - s) < 0.25 for s in sec_starts + drops) or shots[k - 1].get("scene") != sh.get("scene")):
                sfx.append({"name": "whoosh", "at": round(max(0.0, sh["start"] - 0.18), 3)})
        for d in drops:
            if not (shot_at(d) or {}).get("talk"):
                sfx.append({"name": "hit", "at": round(d, 3)})
        for e in final:
            if e["do"] == "zap":
                sfx.append({"name": "zap", "at": e["t"]})
    sfx.sort(key=lambda x: x["at"])
    # Sparing: a sound effect on every accent turns into noise (2026-12-01: ten zaps in 24 s).
    gap = {"whoosh": 1.5, "zap": 3.0, "hit": 3.0}
    dedup, last = [], {}
    for x in sfx:
        if dedup and x["at"] - dedup[-1]["at"] < 0.35:
            continue
        if x["at"] - last.get(x["name"], -99) < gap.get(x["name"], 1.5):
            continue
        dedup.append(x)
        last[x["name"]] = x["at"]
    dedup = dedup[:max(3, int(film / 4))]
    report["sfx"] = len(dedup)
    report["drops"] = drops
    return plan, dedup, report


# =========================================================================== rendering (ffmpeg filters)

def _win(a: float, b: float) -> str:
    return f"between(t,{a:.3f},{b:.3f})"


def shot_filters(fx: dict, secs: float, W: int, H: int, overlays: dict, fps: int = 24) -> tuple[str, str, float]:
    """(motion chain, timed chain, freeze_s) for one shot. The motion chain (zoompan) carries
    punches, pulses, shakes and whips; the timed chain carries flashes, splits, glitches, B&W,
    strobes and the transition halves; freeze is done by the caller with tpad."""
    items = fx.get("fx") or []
    tin, tout = fx.get("tin", "cut"), fx.get("tout", "cut")
    zs, xs, ys = [], [], []
    base = 1.0
    for e in items:
        a, s = e["at"], e["s"]
        if e["do"] == "punch":
            zs.append(f"{0.08 + 0.14 * s:.3f}*gte(it,{a:.3f})*lt(it,{a + 0.28:.3f})*pow(1-(it-{a:.3f})/0.28,2)")
        elif e["do"] == "pulse":
            zs.append(f"{0.02 + 0.04 * s:.3f}*gte(it,{a:.3f})*lt(it,{a + 0.22:.3f})*(1-(it-{a:.3f})/0.22)")
        elif e["do"] == "shake":
            base = max(base, 1.08)
            amp = 0.015 + 0.03 * s
            xs.append(f"{amp:.4f}*iw*sin((it-{a:.3f})*55)*exp(-(it-{a:.3f})*9)*gte(it,{a:.3f})*lt(it,{a + 0.45:.3f})")
            ys.append(f"{amp * 0.7:.4f}*ih*cos((it-{a:.3f})*47)*exp(-(it-{a:.3f})*9)*gte(it,{a:.3f})*lt(it,{a + 0.45:.3f})")
    if tin == "punch":
        zs.append("0.18*lt(it,0.25)*pow(1-it/0.25,2)")
    if tin == "shake":
        base = max(base, 1.08)
        xs.append("0.03*iw*sin(it*55)*exp(-it*9)*lt(it,0.45)")
    if tout == "pull":
        zs.append(f"0.15*gte(it,{secs - 0.25:.3f})*pow((it-{secs - 0.25:.3f})/0.25,2)")
    if tin in ("whip_left", "whip_right"):
        base = max(base, 1.15)
        sgn = "-" if tin == "whip_left" else ""
        xs.append(f"{sgn}0.6*iw*lt(it,0.14)*pow(1-it/0.14,2)")
    if tout in ("whip_left", "whip_right"):
        base = max(base, 1.15)
        sgn = "" if tout == "whip_left" else "-"
        xs.append(f"{sgn}0.6*iw*gte(it,{secs - 0.14:.3f})*pow((it-{secs - 0.14:.3f})/0.14,2)")
    motion = ""
    if zs or xs or ys or base > 1.0:
        z = f"{base:.3f}" + "".join("+" + x for x in zs)
        cx = "(iw-iw/zoom)/2" + "".join("+" + x for x in xs)
        cy = "(ih-ih/zoom)/2" + "".join("+" + y for y in ys)
        # clamp so the picture never shows its edge
        motion = (f"zoompan=z='{z}':x='max(0,min(iw-iw/zoom,{cx}))':y='max(0,min(ih-ih/zoom,{cy}))'"
                  f":d=1:s={W}x{H}:fps={fps}")
    timed = []
    for e in items:
        a, s = e["at"], e["s"]
        if e["do"] == "flash":
            timed += [f"eq=brightness={0.35 + 0.3 * s:.2f}:enable='{_win(a, a + 0.05)}'",
                      f"eq=brightness={0.15 + 0.15 * s:.2f}:enable='{_win(a + 0.05, a + 0.12)}'"]
        elif e["do"] == "rgb":
            d = int(6 + 10 * s)
            timed.append(f"rgbashift=rh=-{d}:bh={d}:edge=wrap:enable='{_win(a, a + 0.12)}'")
        elif e["do"] == "zap":
            d = int(10 + 14 * s)
            timed += [f"rgbashift=rh=-{d}:bh={d}:gv={d // 2}:edge=wrap:enable='{_win(a, a + 0.1)}'",
                      f"eq=brightness=0.45:saturation=2:enable='{_win(a, a + 0.04)}'",
                      f"hue=h=180:enable='{_win(a + 0.04, a + 0.08)}'"]
        elif e["do"] == "glitch":
            timed += [f"swaprect=w=w:h=h/9:x1=0:y1=h/5:x2=0:y2=h*3/5:enable='{_win(a, a + 0.07)}'",
                      f"swaprect=w=w:h=h/12:x1=0:y1=h/2:x2=0:y2=h/8:enable='{_win(a + 0.05, a + 0.13)}'",
                      f"rgbashift=rh=-10:bv=8:edge=wrap:enable='{_win(a, a + 0.14)}'",
                      f"noise=alls=40:allf=t:enable='{_win(a, a + 0.1)}'"]
        elif e["do"] == "strobe":
            timed.append(f"eq=brightness=0.45:enable='{_win(a, a + 0.5)}*lt(mod(n,4),2)'")
        elif e["do"] == "bw":
            timed.append(f"hue=s=0:enable='{_win(a, a + 0.45)}'")
        elif e["do"] == "satpop":
            timed.append(f"eq=saturation={1.5 + 0.5 * s:.2f}:enable='{_win(a, a + 0.2)}'")
        elif e["do"] == "vpulse":
            timed.append(f"vignette=angle=PI/3:enable='{_win(a, a + 0.3)}'")
        elif e["do"] == "blur":
            timed += [f"boxblur=8:1:enable='{_win(a, a + 0.12)}'", f"boxblur=3:1:enable='{_win(a + 0.12, a + 0.25)}'"]
    # transition halves
    if tin == "flash":
        timed.append("fade=t=in:st=0:d=0.12:color=white")
    elif tin == "flash_soft":
        timed.append(f"fade=t=in:st=0:d={min(0.4, secs / 3):.2f}:color=white")
    elif tin == "dip":
        timed.append(f"fade=t=in:st=0:d={min(0.22, secs / 3):.2f}")
    elif tin == "glitch":
        timed += ["swaprect=w=w:h=h/8:x1=0:y1=h/4:x2=0:y2=h*2/3:enable='lt(t,0.08)'",
                  "rgbashift=rh=-14:bh=14:edge=wrap:enable='lt(t,0.12)'", "noise=alls=45:allf=t:enable='lt(t,0.08)'"]
    elif tin == "blur":
        timed += ["boxblur=10:1:enable='lt(t,0.1)'", "boxblur=4:1:enable='between(t,0.1,0.2)'"]
    elif tin in ("whip_left", "whip_right"):
        timed.append("boxblur=luma_radius=22:luma_power=1:enable='lt(t,0.12)'")
    end = secs
    if tout == "flash":
        timed.append(f"fade=t=out:st={max(0.0, end - 0.06):.3f}:d=0.06:color=white")
    elif tout == "flash_soft":
        d = min(0.4, secs / 3)
        timed.append(f"fade=t=out:st={max(0.0, end - d):.3f}:d={d:.2f}:color=white")
    elif tout == "dip":
        d = min(0.22, secs / 3)
        timed.append(f"fade=t=out:st={max(0.0, end - d):.3f}:d={d:.2f}")
    elif tout == "glitch":
        timed += [f"rgbashift=rh=-14:bh=14:edge=wrap:enable='gte(t,{end - 0.08:.3f})'",
                  f"noise=alls=45:allf=t:enable='gte(t,{end - 0.06:.3f})'"]
    elif tout == "blur":
        timed.append(f"boxblur=10:1:enable='gte(t,{end - 0.1:.3f})'")
    elif tout in ("whip_left", "whip_right"):
        timed.append(f"boxblur=luma_radius=22:luma_power=1:enable='gte(t,{end - 0.12:.3f})'")
    # continuous overlays
    ov = overlays or {}
    if ov.get("vhs"):
        timed += ["chromashift=cbh=4:crh=-4", "eq=saturation=0.85",
                  f"drawgrid=w=iw:h=4:t=1:c=black@0.18"]
    if ov.get("grain"):
        timed.append(f"noise=alls={int(4 + 10 * ov['grain'])}:allf=t")
    if ov.get("glow"):
        timed.append(f"split[gg0][gg1];[gg1]gblur=sigma=14[gg2];[gg0][gg2]blend=c0_mode=screen:c0_opacity={ov['glow']:.2f}")
    if ov.get("vignette"):
        timed.append(f"vignette=angle=PI/{max(3.0, 7 - 4 * ov['vignette']):.1f}")
    if ov.get("letterbox") and W >= H * 0.9:
        bar = int((H - W / 2.39) / 2) if W > H else int(H * 0.08)
        timed.append(f"drawbox=x=0:y=0:w=iw:h={bar}:c=black:t=fill,drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:c=black:t=fill")
    elif ov.get("letterbox"):
        bar = int(H * 0.06)
        timed.append(f"drawbox=x=0:y=0:w=iw:h={bar}:c=black:t=fill,drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:c=black:t=fill")
    if ov.get("border") in ("white", "polaroid", "film"):
        m = int(min(W, H) * 0.045)
        bottom = int(min(W, H) * 0.16) if ov["border"] == "polaroid" else m
        col = "black" if ov["border"] == "film" else "0xF7F5F0"
        timed.append(f"scale={W - 2 * m}:{H - m - bottom},pad={W}:{H}:{m}:{m}:color={col}")
    freeze = 0.0
    for e in items:
        if e["do"] == "freeze":
            freeze = max(freeze, min(0.6, secs * 0.4))
    return motion, ",".join(timed), freeze


def ramp_plan(fx: dict) -> bool:
    return any(e["do"] == "ramp" for e in fx.get("fx") or [])


# =========================================================================== sound effects (made here)

SFX = {
    # name: (seconds, ffmpeg lavfi source) -- generated once, no licence questions.
    "whoosh": (0.5, "anoisesrc=d=0.5:c=pink:a=0.6,highpass=f=300,lowpass=f=4500,"
                    "afade=t=in:d=0.32:curve=exp,afade=t=out:st=0.32:d=0.18"),
    "hit": (0.7, "aevalsrc='0.9*sin(2*PI*52*t)*exp(-5*t)+0.3*sin(2*PI*104*t)*exp(-9*t)':d=0.7,"
                 "afade=t=in:d=0.004"),
    "zap": (0.3, "aevalsrc='0.5*sin(2*PI*(2600-2200*t/0.3)*t)*exp(-10*t)':d=0.3,highpass=f=400"),
}


def sfx_path(base: Path, name: str) -> Path | None:
    import subprocess
    p = base / f"{name}.wav"
    if p.exists():
        return p
    if name not in SFX:
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    secs, src = SFX[name]
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", src, "-t", str(secs),
                        "-ac", "2", "-ar", "48000", str(p)], capture_output=True, timeout=60)
    return p if r.returncode == 0 and p.exists() else None


# =========================================================================== the designer (LLM)

DESIGN_RULES = """\
You design TEMPLATES for short videos: a style layer put over a finished cut. A template never
chooses moments; it says what happens on the music's beats, downbeats, new sections and the drop,
plus a colour grade, text style and overlays. Answer JSON only, in the given schema.

Vocabulary (use ONLY these words):
- family (pick ONE; every accent must belong to it): """ + ", ".join(FAMILIES) + """
- accents ("do"): """ + "; ".join(f"{k} = {v[0]} [{'/'.join(sorted(v[1]))}]" for k, v in ACCENTS.items()) + """
- "on": beat (every beat), downbeat (bar starts), section (a new part of the song), drop (the big
  moment), first, last. "energy": low | mid | high | any. "every": 1-8 (use every 2nd, 4th...).
  "strength": 0.1-1.
- transitions per energy (low, mid, high) and at a new "section" and on the "drop": """ + ", ".join(TRANSITIONS) + """
  (low energy only: cut, dip, flash_soft, blur, punch).
- grade: """ + ", ".join(GRADES) + """
- overlays: grain 0-1, vignette 0-1, glow 0-0.5, vhs true/false, letterbox true/false,
  datestamp true/false, border none|white|polaroid|film.
- text: font and title_font from """ + ", ".join(FONTS) + """; case upper|lower|as_is;
  anim pop|fade|slide|typewriter; accent colour as 6 hex digits.
- sfx true/false (whoosh on big transitions, hit on the drop); music: a short mood for a new song;
  pace calm|upbeat|energetic; fade [in seconds, out seconds].

How pros blend these (follow them):
1. Intensity follows the music: calm parts clean (grade only, maybe a gentle pulse), mid parts get
   punches on downbeats, the high parts and the DROP get the strong accents. Contrast makes the
   drop land; do not put strong accents everywhere.
2. Accents go on downbeats; big transitions at a new section; the heaviest hit on the drop.
3. One effect family, one grade, at most two fonts. Mixing families looks cheap.
4. 2-5 rules are plenty. Strobe only on the drop. Never more than one accent per beat.
5. Name it in 1-3 words people would understand ("Neon rush", "Soft summer"), tagline under 8 words.
Make each template DIFFERENT from the others you write and from the built-ins listed."""

RULE_SCHEMA = {"type": "object", "properties": {
    "on": {"type": "string", "enum": ON}, "do": {"type": "string", "enum": list(ACCENTS)},
    "energy": {"type": "string", "enum": ENERGY}, "every": {"type": "integer"},
    "strength": {"type": "number"}}, "required": ["on", "do", "energy", "every", "strength"]}
TEMPLATE_SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string"}, "tagline": {"type": "string"},
    "family": {"type": "string", "enum": FAMILIES}, "grade": {"type": "string", "enum": list(GRADES)},
    "rules": {"type": "array", "items": RULE_SCHEMA},
    "transitions": {"type": "object", "properties": {k: {"type": "string", "enum": list(TRANSITIONS)}
                                                     for k in ("low", "mid", "high", "section", "drop")},
                    "required": ["low", "mid", "high", "section", "drop"]},
    "overlays": {"type": "object", "properties": {
        "grain": {"type": "number"}, "vignette": {"type": "number"}, "glow": {"type": "number"},
        "vhs": {"type": "boolean"}, "letterbox": {"type": "boolean"}, "datestamp": {"type": "boolean"},
        "border": {"type": "string", "enum": BORDERS}}},
    "text": {"type": "object", "properties": {
        "font": {"type": "string", "enum": FONTS}, "title_font": {"type": "string", "enum": FONTS},
        "case": {"type": "string", "enum": ["upper", "lower", "as_is"]},
        "anim": {"type": "string", "enum": TEXT_ANIMS}, "accent": {"type": "string"}}},
    "sfx": {"type": "boolean"}, "music": {"type": "string"},
    "pace": {"type": "string", "enum": ["calm", "upbeat", "energetic"]},
    "fade": {"type": "array", "items": {"type": "number"}}},
    "required": ["name", "tagline", "family", "grade", "rules", "transitions", "overlays", "text", "sfx"]}
DESIGN_SCHEMA = {"type": "object", "properties": {
    "templates": {"type": "array", "items": TEMPLATE_SCHEMA}}, "required": ["templates"]}


def describe_cut(shots: list[dict], sections: list[dict], kind: str, brief: str, tags: list[str]) -> str:
    film = shots[-1]["start"] + shots[-1]["seconds"] if shots else 0
    secs, drops = music_map([dict(s) for s in sections], film)
    parts = "; ".join(f"{s['start']:.0f}-{min(s['end'], film):.0f}s {s['level']}" for s in secs)
    return (f"The cut: a {kind} video, {film:.0f} s, {len(shots)} shots; "
            f"{sum(1 for s in shots if s.get('talk'))} shots where someone talks (kept clean). "
            f"Music energy by part: {parts or 'no music'}; drop at "
            f"{', '.join(f'{d:.0f}s' for d in drops) or 'none'}. What is in it: {', '.join(tags[:15]) or 'unknown'}. "
            f"The person's brief: {brief or '(none)'}")


def builtin_summary() -> str:
    return "; ".join(f"{t['name']} ({t['family']}: {', '.join(effect_chips(t)) or 'clean'})" for t in BUILTINS)
