"""Kinds of video made from the person's own footage, and the looks they can wear (2026-12-01).

The user asked for four kinds on top of the footage auto-cut (app/footage.py): the music montage
(extended with THEMES), a PRODUCT video, a RECIPE video and a TRAVEL VLOG -- "do research on what
will be most intuitive for our users", then "be very careful and let the local LLM know how to
handle the requests (flash next and 27b both)".

What the research found (competitors: Magisto, CapCut AutoCut, Apple Memories, VN, Quik; ad and
food-video guides), and what this module turns it into:
- One visual card per kind, at most three questions with defaults, a draft at once, and the look
  changeable on the finished cut (Apple/Magisto). So: KINDS[...]["ask"], and a theme switch that
  re-renders the shots without planning again (footage.set_look).
- A THEME is a bundle -- pace, transitions, colour grade, fonts, music mood, opening/ending -- and
  never changes which moments are chosen (only "prefer motion" / "prefer wide").
- Product: hook in under 2 s, hero shot with the name, one close-up per feature with its caption,
  in use, an end card with name, offer and call to action. NEVER a claim or price the person did
  not give (captions are checked in code, not trusted to the model).
- Recipe: the finished dish first, ingredients, steps STRICTLY in the order they were filmed with
  numbered captions, long stirring/simmering sped up (never speech), plating at the end.
- Travel: a fast cold open, the trip title over a wide shot, then day by day / place by place
  (capture time + GPS from the files, app/geo.py) with a place card, talking kept with its own
  sound and the music ducked under it, a calm ending.

The thinking model (the person's choice: 27B or Flash-Next) only CHOOSES moments for named slots
and writes short captions; structure, counts, order, timing, beat snapping and every caption rule
are enforced here, so a model that answers loosely still gives a correct video, and a model that
is unavailable falls back to choosing by roles and scores.
"""
from __future__ import annotations

import json
import logging
import random
import re
from datetime import datetime

log = logging.getLogger("studio.cutkinds")

# =========================================================================== kinds

KINDS = {
    "montage": {
        "icon": "🎵", "name": "Music montage", "tagline": "your best moments, cut on the beat",
        "theme": "auto", "lengths": [15, 30, 60], "length": "auto",
        "ask": [],
    },
    "product": {
        "icon": "🛍", "name": "Product video", "tagline": "hook, features, price, call to action",
        "theme": "clean", "length": 20,
        "ask": [
            {"key": "name", "label": "Product name", "type": "text", "max": 60,
             "placeholder": "e.g. AeroBrew travel mug"},
            {"key": "features", "label": "Up to 3 things to show off", "type": "list", "n": 3, "max": 48,
             "placeholder": ["Leak-proof lid", "Keeps coffee hot 8 hours", "Fits a car cup holder"],
             "help": "One short line each; shown as a caption over the shot that shows it. Leave empty and "
                     "the captions only name what is visible — the studio never invents claims."},
            {"key": "offer", "label": "Price or offer", "type": "text", "max": 60, "optional": True,
             "placeholder": "e.g. ₹1,499 · free delivery"},
            {"key": "cta", "label": "Call to action", "type": "chips", "default": "Shop now",
             "options": ["Shop now", "Link in bio", "Order today", "Learn more"], "custom": True},
            {"key": "where", "label": "Where will it run?", "type": "chips", "default": "social",
             "options": [["social", "Reels / TikTok / Shorts", "9:16 · about 20 s"],
                         ["store", "My shop / feed", "1:1 · about 30 s"],
                         ["marketplace", "Amazon / marketplace", "16:9 · about 45 s"]]},
        ],
    },
    "recipe": {
        "icon": "🍳", "name": "Recipe video", "tagline": "the dish first, then step by step",
        "theme": "fresh", "lengths": [30, 60, 90], "length": 30,
        "ask": [
            {"key": "dish", "label": "Dish name", "type": "text", "max": 60, "placeholder": "e.g. Paneer butter masala"},
            {"key": "style", "label": "Style", "type": "chips", "default": "quick",
             "options": [["quick", "Quick recipe", "music + captions, no talking"],
                         ["talk", "Me cooking", "keeps my talking, music underneath"]]},
            {"key": "recipe", "label": "Ingredients and steps", "type": "textarea", "max": 2500, "optional": True,
             "placeholder": "Paste the recipe if you have it -- the captions then follow it word for word.\n"
                            "e.g. 200 g paneer, 2 tomatoes, butter, cream...\n1. Fry the onions\n2. Add the tomatoes"},
        ],
    },
    "travel": {
        "icon": "✈️", "name": "Travel vlog", "tagline": "day by day, place by place",
        "theme": "adventure", "lengths": [60, 180, 300], "length": 60,
        "ask": [
            {"key": "title", "label": "Trip title", "type": "text", "max": 60,
             "placeholder": "e.g. Kyoto in November"},
            {"key": "talk", "label": "Keep my talking", "type": "switch", "default": True,
             "help": "Where you speak to the camera, your words stay with their own sound (with "
                     "subtitles) and the music goes quiet underneath."},
        ],
    },
}
KIND_ORDER = ["montage", "product", "recipe", "travel"]

WHERE = {"social": ("9:16", 20), "store": ("1:1", 30), "marketplace": ("16:9", 45)}

# =========================================================================== themes

# grade: an ffmpeg filter chain applied to every footage shot before its captions.
# tin: the transition INTO a shot inside a part; part_tin: at a new part / segment / day.
THEMES = {
    "natural": {"name": "Natural", "sub": "true colour, clean cuts", "pace": None,
                "grade": "eq=contrast=1.04:saturation=1.06", "tin": "cut", "part_tin": "cut",
                "title_font": "Poppins SemiBold", "font": "Poppins SemiBold", "upper": False,
                "accent": "FFFFFF", "music": "uplifting modern pop, warm", "fade": (0.3, 1.0)},
    "energetic": {"name": "Energetic", "sub": "a cut on every beat, punchy colour", "pace": "energetic",
                  "grade": "eq=contrast=1.12:saturation=1.28,unsharp=5:5:0.4", "tin": "cut",
                  "part_tin": "flash", "drop": "zoom", "title_font": "Anton", "font": "Poppins ExtraBold",
                  "upper": True, "accent": "FFE14D",
                  "music": "driving energetic electronic pop, punchy drums, big drop", "fade": (0.0, 0.4)},
    "cinematic": {"name": "Cinematic", "sub": "slow, wide, film colour", "pace": "calm",
                  "grade": "colorbalance=rs=-0.06:gs=-0.01:bs=0.07:rh=0.07:gh=0.01:bh=-0.06,"
                           "eq=contrast=1.08:saturation=0.9,vignette=PI/5",
                  "tin": "cut", "part_tin": "dip", "title_font": "Bebas Neue", "font": "Poppins",
                  "upper": True, "spacing": 8, "accent": "E8C987", "prefer": "wide",
                  "music": "cinematic orchestral build, emotional strings and big drums", "fade": (0.8, 1.6)},
    "nostalgic": {"name": "Nostalgic", "sub": "warm, faded, film grain", "pace": "calm",
                  # Warm and faded: lifted blacks, softened whites, less colour, grain. (curves'
                  # "vintage" preset turned skin and food magenta -- 2026-12-01 contact sheet.)
                  "grade": "colorbalance=rs=0.07:gs=0.02:bs=-0.08:rm=0.05:bm=-0.05,"
                           "eq=saturation=0.8:contrast=0.92:brightness=0.02,curves=all='0/0.07 1/0.93',"
                           "noise=alls=7:allf=t,vignette=PI/4.5",
                  "tin": "cut", "part_tin": "dip", "title_font": "Special Elite", "font": "Special Elite",
                  "upper": False, "accent": "F2D29B", "datestamp": True,
                  "music": "warm nostalgic lo-fi indie, soft guitar, tape warmth", "fade": (0.6, 1.4)},
    "dreamy": {"name": "Dreamy", "sub": "soft light, gentle white fades", "pace": "calm",
               # The glow is blended on brightness only: screen-blending the colour planes of
               # YUV turned everything pink (2026-12-01 contact sheet).
               "grade": "eq=brightness=0.03:contrast=0.92:saturation=0.9,format=yuv420p,"
                        "split[g0][g1];[g1]gblur=sigma=14[g2];[g0][g2]blend=c0_mode=screen:c0_opacity=0.3",
               "tin": "cut", "part_tin": "flash_soft", "title_font": "Great Vibes", "title_scale": 1.5,
               "font": "Poppins",
               "upper": False, "accent": "FFFFFF",
               "music": "romantic piano and soft strings, gentle and warm", "fade": (0.8, 1.6)},
    "chill": {"name": "Chill", "sub": "relaxed, soft tones", "pace": "upbeat",
              "grade": "eq=contrast=0.95:saturation=0.9:gamma=1.03,colorbalance=rm=0.03:bm=-0.02",
              "tin": "cut", "part_tin": "dip", "title_font": "Poppins", "font": "Poppins", "upper": False,
              "lower": True, "accent": "FFFFFF", "music": "chill lo-fi hip hop, mellow keys, soft beat",
              "fade": (0.5, 1.2)},
    "fun": {"name": "Fun", "sub": "bright, bouncy, playful", "pace": "upbeat",
            "grade": "eq=saturation=1.35:contrast=1.06:brightness=0.02", "tin": "cut", "part_tin": "zoom",
            "title_font": "Luckiest Guy", "font": "Poppins ExtraBold", "upper": False, "accent": "FF5DA2",
            "prefer": "motion", "music": "happy upbeat pop, ukulele, claps and whistles", "fade": (0.0, 0.6)},
    "clean": {"name": "Clean", "sub": "true colour, crisp text", "pace": "upbeat",
              "grade": "eq=contrast=1.05:saturation=1.05,unsharp=5:5:0.3", "tin": "cut", "part_tin": "cut",
              "title_font": "Poppins ExtraBold", "font": "Poppins SemiBold", "upper": False,
              "accent": "FFFFFF", "music": "modern minimal pop, light confident beat", "fade": (0.0, 0.6)},
    "adventure": {"name": "Adventure", "sub": "bold skies, big moments", "pace": "upbeat",
                  "grade": "eq=contrast=1.14:saturation=1.12,"
                           "colorbalance=bs=0.04:rh=0.03:bh=-0.03,vignette=PI/6",
                  "tin": "cut", "part_tin": "whip", "title_font": "Bebas Neue", "font": "Poppins SemiBold",
                  "upper": True, "spacing": 4, "accent": "FFD166", "prefer": "wide",
                  "music": "uplifting anthemic indie folk, stomps and claps, building", "fade": (0.4, 1.4)},
    "fresh": {"name": "Fresh", "sub": "warm, appetising colour", "pace": "upbeat",
              "grade": "eq=saturation=1.2:contrast=1.06:brightness=0.015,colorbalance=rm=0.04:gm=0.01:bm=-0.04",
              "tin": "cut", "part_tin": "cut", "title_font": "Poppins ExtraBold", "font": "Poppins ExtraBold",
              "upper": False, "accent": "FFB347", "music": "light playful acoustic, upbeat kitchen groove",
              "fade": (0.0, 0.8)},
}
THEME_ORDER = ["natural", "energetic", "cinematic", "nostalgic", "dreamy", "chill", "fun", "clean",
               "adventure", "fresh"]


def auto_theme(kind: str, brief: str, pace: str | None) -> str:
    """The look when the person leaves it on Suggested."""
    if kind != "montage":
        return KINDS[kind]["theme"]
    b = (brief or "").lower()
    for words, th in ((("wedding", "love", "anniversary", "engage", "romantic"), "dreamy"),
                      (("birthday", "party", "celebrat", "festival", "diwali", "holi", "kids", "fun"), "fun"),
                      (("travel", "trip", "hike", "mountain", "road", "adventure", "beach"), "adventure"),
                      (("memories", "throwback", "old", "years", "grandma", "grandpa", "childhood"), "nostalgic"),
                      (("sport", "gym", "match", "race", "workout", "dance", "concert"), "energetic"),
                      (("food", "cook", "recipe", "restaurant", "cafe"), "fresh")):
        if any(w in b for w in words):
            return th
    return {"energetic": "energetic", "calm": "cinematic"}.get(pace or "", "natural")


def theme_of(settings: dict) -> dict:
    """The caption/colour side of a cut's look: its template (app/vtemplates.py, 2026-12-01) when
    it has one, else one of the original looks."""
    from app import vtemplates
    td = (settings or {}).get("template")
    if isinstance(td, dict):
        return vtemplates.theme_dict(td)
    key = (settings or {}).get("theme") or "natural"
    if key in THEMES:
        return {"key": key, **THEMES[key]}
    if key in vtemplates.BUILTIN:
        return vtemplates.theme_dict(vtemplates.BUILTIN[key])
    return {"key": "natural", **THEMES["natural"]}


def for_ui() -> dict:
    return {"kinds": [{"key": k, **{x: KINDS[k][x] for x in ("icon", "name", "tagline", "ask", "theme")},
                       "lengths": KINDS[k].get("lengths"), "length": KINDS[k].get("length")}
                      for k in KIND_ORDER],
            "themes": [{"key": k, "name": THEMES[k]["name"], "sub": THEMES[k]["sub"]} for k in THEME_ORDER]}


def clean_answers(kind: str, raw: dict | None) -> dict:
    """Only the answers this kind asks for, trimmed and typed."""
    raw = raw if isinstance(raw, dict) else {}
    out: dict = {}
    for q in KINDS.get(kind, {}).get("ask", []):
        v = raw.get(q["key"])
        if q["type"] == "list":
            vals = v if isinstance(v, list) else [x for x in re.split(r"[\n;]+", str(v or ""))]
            out[q["key"]] = [str(x).strip()[: q.get("max", 60)] for x in vals if str(x).strip()][: q.get("n", 3)]
        elif q["type"] == "switch":
            out[q["key"]] = q.get("default", False) if v is None else bool(v)
        elif q["type"] == "chips":
            keys = [o[0] if isinstance(o, list) else o for o in q["options"]]
            s = str(v or "").strip()[:40]
            out[q["key"]] = s if (s in keys or (q.get("custom") and s)) else q.get("default")
        else:
            out[q["key"]] = str(v or "").strip()[: q.get("max", 200)]
    return out


# =========================================================================== video filters

def transition_vf(tin: str | None, tout: str | None, secs: float, fade_in: float = 0.0,
                  fade_out: float = 0.0) -> str:
    """Effects at the start/end of ONE shot, so cuts stay exactly where the beat put them."""
    f = []
    d_in = {"dip": 0.22, "flash": 0.14, "flash_soft": 0.4}.get(tin or "", 0)
    if fade_in > 0:
        f.append(f"fade=t=in:st=0:d={min(fade_in, secs / 2):.2f}")
    elif d_in:
        col = ":color=white" if tin and tin.startswith("flash") else ""
        f.append(f"fade=t=in:st=0:d={min(d_in, secs / 3):.2f}{col}")
    d_out = {"dip": 0.22, "flash_soft": 0.4}.get(tout or "", 0)
    if fade_out > 0:
        d = min(fade_out, secs / 2)
        f.append(f"fade=t=out:st={max(0.0, secs - d):.3f}:d={d:.2f}")
    elif d_out:
        col = ":color=white" if tout == "flash_soft" else ""
        d = min(d_out, secs / 3)
        f.append(f"fade=t=out:st={max(0.0, secs - d):.3f}:d={d:.2f}{col}")
    return ",".join(f)


def motion_in_vf(tin: str | None, W: int, H: int) -> str:
    """A zoom punch or a whip at the start of a shot (video at W x H, 24 fps)."""
    if tin == "zoom":
        return (f"zoompan=z='if(lt(it,0.28),1.16-0.57*it,1)':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2'"
                f":d=1:s={W}x{H}:fps=24")
    if tin == "whip":
        return (f"zoompan=z='if(lt(it,0.2),1.18,1)':x='if(lt(it,0.2),(iw-iw/zoom)*(1-it/0.2),0)'"
                f":y='(ih-ih/zoom)/2':d=1:s={W}x{H}:fps=24,boxblur=lr=26:lp=1:enable='lt(t,0.16)'")
    return ""


# =========================================================================== captions (ASS)

def _ass_colour(hexrgb: str, alpha: int = 0) -> str:
    h = (hexrgb or "FFFFFF").lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _esc(t: str) -> str:
    return str(t).replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", "\\N")


def _script_font(text: str, font: str) -> str:
    if re.search(r"[ऀ-ॿ]", text or ""):
        return "Noto Sans Devanagari"
    if re.search(r"[က-႟]", text or ""):
        return "Noto Sans Myanmar"
    return font


def _case(theme: dict, text: str, title: bool = False) -> str:
    if theme.get("upper") and title:
        return text.upper()
    if theme.get("lower") and title:
        return text.lower()
    return text


def _ts(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def ass_for_shot(caption: dict | None, subs: list | None, secs: float, W: int, H: int, theme: dict) -> str | None:
    """The shot's text as an ASS script, or None. Text stays inside the safe zones the platforms
    leave free of their buttons: ~20% at the bottom and ~9% at the top of a vertical video."""
    if not (caption and caption.get("text")) and not subs:
        return None
    base = min(W, H)
    vertical = H > W
    bottom = int(H * (0.2 if vertical else 0.09))
    top = int(H * (0.09 if vertical else 0.07))
    side = int(W * 0.07)
    # Sized for a phone held at arm's length: a 1080-wide reel's captions are ~75 px. Script
    # faces (Great Vibes) read smaller than their size, so a theme can scale its title.
    title_size = int(base * 0.125 * theme.get("title_scale", 1.0))
    cap_size, sub_size, small = int(base * 0.07), int(base * 0.056), int(base * 0.05)
    acc = theme.get("accent", "FFFFFF")
    spacing = theme.get("spacing", 0)
    tf, cf = theme.get("title_font", "Poppins SemiBold"), theme.get("font", "Poppins SemiBold")
    styles = [
        # Name, font, size, primary, outline colour, back colour, bold, spacing, borderstyle, outline, shadow, align, mL, mR, mV
        ("Title", tf, title_size, "FFFFFF", "000000", (0x80, "000000"), 0, spacing, 1, 3, 2, 5, side, side, 0),
        ("Caption", cf, cap_size, "FFFFFF", "000000", (0x55, "000000"), 0, 0, 3, 14, 0, 2, side, side, bottom),
        ("Step", cf, cap_size, "111111", acc if acc != "FFFFFF" else "FFFFFF", (0x00, acc), 0, 0, 3, 14, 0, 8, side, side, top),
        ("Label", cf, int(cap_size * 0.86), "FFFFFF", "000000", (0x50, "000000"), 0, 0, 3, 12, 0, 7, side, side, top),
        ("Place", tf, int(title_size * 0.9), "FFFFFF", "000000", (0x80, "000000"), 0, spacing, 1, 3, 2, 1, side, side, bottom),
        ("Small", cf, small, acc, "000000", (0x80, "000000"), 0, 2, 1, 2, 1, 1, side, side, bottom),
        ("CTA", cf, cap_size, "111111", "FFFFFF", (0x00, acc if acc != "FFFFFF" else "FFFFFF"), 1, 0, 3, 18, 0, 5, side, side, 0),
        ("Sub", "Poppins SemiBold", sub_size, "FFFFFF", "000000", (0x60, "000000"), 0, 0, 3, 10, 0, 2, side, side, bottom),
    ]
    lines = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
             "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
             "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
             "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
             "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"]
    for n, font, size, prim, outl, (ba, back), bold, sp, bs, ol, sh, al, ml, mr, mv in styles:
        lines.append(f"Style: {n},{font},{size},{_ass_colour(prim)},{_ass_colour(prim)},{_ass_colour(outl)},"
                     f"{_ass_colour(back, ba)},{-1 if bold else 0},0,0,0,100,100,{sp},0,{bs},{ol},{sh},{al},"
                     f"{ml},{mr},{mv},1")
    lines += ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    end = max(0.3, secs - 0.02)

    def ev(style, a, b, text, tags=""):
        font = theme.get("title_font") if style in ("Title", "Place") else theme.get("font")
        f2 = _script_font(text, font)
        fn = f"\\fn{f2}" if f2 != font else ""
        lines.append(f"Dialogue: 0,{_ts(a)},{_ts(b)},{style},,0,0,0,,{{{tags}{fn}}}{_esc(text)}")

    if caption and caption.get("text"):
        st = caption.get("style") or "caption"
        txt = str(caption["text"]).strip()
        # A caption that carries on from the shot before (same step / feature) does not fade in.
        fi, fo = (0 if caption.get("quiet") else 180), 180
        if st == "title":
            ev("Title", 0.15, end, _case(theme, txt, True),
               f"\\fad(300,{fo})\\fscx92\\fscy92\\t(0,450,\\fscx100\\fscy100)")
        elif st == "place":
            parts = [p.strip() for p in txt.split("·")]
            if len(parts) >= 2:
                ev("Small", 0.1, end, _case(theme, parts[0], True), f"\\fad({fi},{fo})\\pos({side},{H - bottom - int(title_size * 0.95)})\\an1")
                ev("Place", 0.2, end, _case(theme, " · ".join(parts[1:]), True), f"\\fad(250,{fo})\\an1")
            else:
                ev("Place", 0.2, end, _case(theme, txt, True), f"\\fad(250,{fo})\\an1")
        elif st == "step":
            ev("Step", 0.05, end, txt, f"\\fad({fi},{fo})")
        elif st == "label":
            ev("Label", 0.1, end, txt, f"\\fad({fi},{fo})")
        elif st == "cta":
            rows = [r for r in txt.split("\n") if r.strip()]
            ys = [0.40, 0.50, 0.61] if vertical else [0.34, 0.50, 0.66]
            if rows:
                ev("Title", 0.1, end, _case(theme, rows[0], True), f"\\fad(250,{fo})\\an5\\pos({W // 2},{int(H * ys[0])})")
            if len(rows) >= 3:
                ev("Caption", 0.3, end, rows[1], f"\\fad(250,{fo})\\an5\\pos({W // 2},{int(H * ys[1])})")
                ev("CTA", 0.55, end, rows[2], f"\\fad(200,{fo})\\an5\\pos({W // 2},{int(H * ys[2])})"
                                             f"\\fscx90\\fscy90\\t(550,800,\\fscx100\\fscy100)")
            elif len(rows) == 2:
                ev("CTA", 0.45, end, rows[1], f"\\fad(200,{fo})\\an5\\pos({W // 2},{int(H * ys[2])})")
        elif st == "date":
            ev("Small", 0.0, end, txt, "\\an3\\fad(200,200)")
        else:
            ev("Caption", 0.08, end, txt, f"\\fad({fi},{fo})")
    for s in subs or []:
        a, b = float(s.get("from", 0)), float(s.get("to", 0))
        if b <= 0 or a >= secs:
            continue
        ev("Sub", max(0.0, a), min(end, b), str(s.get("text") or "")[:160])
    return "\n".join(lines) + "\n"


# =========================================================================== caption rules

_MONEY = re.compile(r"(\d|%|₹|\$|€|£|¥|rs\.?\s|free\b|guarantee|best\b|#1|cheapest|warranty|sale\b|off\b)", re.I)


def safe_visible_caption(text: str) -> str:
    """A caption the model wrote with no facts from the person: it may NAME what is visible, never
    claim, price or number anything (2026-12-01 rule: the studio never invents claims)."""
    t = re.sub(r"\s+", " ", str(text or "")).strip().strip("\"'")
    if not t or _MONEY.search(t):
        return ""
    words = t.split()
    return " ".join(words[:5])[:40]


def strip_unknown_numbers(text: str, allowed_source: str) -> str:
    """Quantities and times only when the person's own recipe has them."""
    src = allowed_source or ""
    def keep(m):
        return m.group(0) if m.group(0) in src else ""
    t = re.sub(r"\d+(?:[.,/]\d+)?\s*(?:g|kg|ml|l|min|mins|minutes|sec|s|tbsp|tsp|cups?|°c|°f|hours?|hrs?)?\b",
               keep, str(text or ""), flags=re.I)
    return re.sub(r"\s+", " ", t).strip(" ,.-")


def recipe_lines(recipe: str) -> tuple[list[str], list[str]]:
    """(ingredients, steps) from a pasted recipe."""
    ing, steps = [], []
    for raw in (recipe or "").splitlines():
        line = raw.strip(" \t-•*·")
        if not line:
            continue
        m = re.match(r"^(?:step\s*)?(\d{1,2})[.):\-]\s*(.+)$", line, re.I)
        if m:
            steps.append(m.group(2).strip())
        elif re.match(r"^(ingredients?|method|steps?|directions?)\s*:?\s*$", line, re.I):
            continue
        elif steps:
            steps.append(line)
        else:
            ing += [x.strip() for x in re.split(r",(?![^(]*\))", line) if x.strip()]
    return ing[:14], steps[:14]


def _short(t: str, n: int = 44) -> str:
    t = re.sub(r"\s+", " ", str(t or "")).strip()
    if len(t) <= n:
        return t
    cut = t[:n].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "…"


# =========================================================================== items helpers

ROLES = ["talking_to_camera", "hands_at_work", "product_closeup", "product_in_use", "unboxing",
         "ingredients", "food_raw", "cooking_process", "food_finished", "plated_dish",
         "establishing_wide", "aerial", "landmark", "street_life", "nature_view", "selfie", "group",
         "sign_or_text", "transport"]


def has(it: dict, *roles: str) -> bool:
    r = set(it.get("roles") or [])
    tags = set(it.get("tags") or [])
    what = (it.get("what") or "").lower()
    if r & set(roles):
        return True
    if it.get("roles") is not None:
        return False                     # watched with roles: trust them, not loose words
    # Footage watched before roles existed: read the description and tags instead.
    hints = {
        "food_finished": ("finished", "served", "plated", "garnish", "bowl of", "plate of", "dish"),
        "plated_dish": ("plated", "served", "garnish", "plate of"),
        "cooking_process": ("stir", "simmer", "boil", "fry", "frying", "cook", "pan", "pot", "bake", "saute"),
        "ingredients": ("ingredients", "spices", "laid out", "raw vegetables"),
        "food_raw": ("chop", "cut", "raw", "slice", "peel"),
        "hands_at_work": ("hands", "hand "),
        "product_closeup": ("close-up", "closeup", "close up", "product"),
        "unboxing": ("unbox", "box", "package", "opening"),
        "establishing_wide": ("view of", "skyline", "panorama", "street", "city", "landscape"),
        "landmark": ("temple", "tower", "castle", "shrine", "monument", "cathedral", "palace"),
        "nature_view": ("sunset", "sunrise", "beach", "mountain", "sea", "river", "lake", "forest"),
        "talking_to_camera": ("talks to the camera", "speaks to the camera", "talking to camera", "vlog"),
    }
    for role in roles:
        if any(re.search(r"\b" + re.escape(h), what) for h in hints.get(role, ())):
            return True
    return False


def order_key(it: dict) -> tuple:
    """When something was filmed: capture time if known, else file order and time in the file."""
    t = it.get("t")
    return (0 if t is not None else 1, t if t is not None else 0, it.get("idx", 0), it.get("from") or 0)


# =========================================================================== planning: segments

def plan_spec(kind: str, ans: dict, L: float, items: list[dict], keep_talk: bool) -> list[dict]:
    """The slots of the video, in screen order, with how many shots each needs and how long."""
    strong = [x for x in items if x["score"] >= 5 and not x.get("talk")]
    n_strong = max(1, len(strong))
    if kind == "product":
        feats = ans.get("features") or []
        nf = len(feats) or min(3, max(1, n_strong // 4))
        fixed = 1.8 + 2.6 + 3.0
        talk_s = min(8.0, L * 0.3) if keep_talk and any(x.get("talk") for x in items) else 0.0
        left = max(4.0, L - fixed - talk_s)
        per_feat = max(1, round(left * 0.62 / nf / 2.8))
        use_n = max(1, round(left * 0.38 / 2.3))
        spec = [{"key": "hook", "n": 1, "secs": 1.8, "label": "Hook (first 2 seconds): the most striking moving shot of the product"},
                {"key": "hero", "n": 1, "secs": 2.6, "label": "Hero: the cleanest, sharpest, centred shot of the product"}]
        if talk_s:
            spec.append({"key": "talk", "n": 1, "secs": 0, "talk": True, "label": "A spoken line about the product (T ids only), optional"})
        for i in range(nf):
            spec.append({"key": f"feature{i + 1}", "n": per_feat, "secs": 2.8,
                         "label": f"Feature {i + 1}" + (f": \"{feats[i]}\" -- shots that SHOW this" if i < len(feats) else
                                                        ": a close-up of one visible detail")})
        spec += [{"key": "in_use", "n": use_n, "secs": 2.3, "label": "In use / unboxing / lifestyle"},
                 {"key": "end", "n": 1, "secs": 3.0, "reuse": True, "label": "End card background: a calm, clean shot of the product (may repeat the hero)"}]
        return spec
    if kind == "recipe":
        ing, steps = recipe_lines(ans.get("recipe") or "")
        talky = ans.get("style") == "talk"
        has_ing = any(has(x, "ingredients", "food_raw") for x in items)
        fixed = 2.2 + 3.2 + (2.8 if has_ing else 0)
        left = max(6.0, L - fixed)
        shot_s = 2.4 if L <= 40 else 3.0
        n_shots = max(2, round(left / shot_s))
        n_steps = len(steps) if steps else max(2, min(8, round(n_shots / 1.6)))
        spec = [{"key": "hook", "n": 1, "secs": 2.2, "label": "Hook: the FINISHED dish at its most appetising (a pour, a cut, steam)"}]
        if has_ing:
            spec.append({"key": "ingredients", "n": 1, "secs": 2.8, "label": "Ingredients laid out"})
        spec.append({"key": "steps", "n": n_shots, "steps": n_steps, "secs": shot_s, "talk_ok": talky,
                     "label": f"The cooking, as {n_steps} steps in the order they were filmed, {n_shots} shots in all"})
        spec.append({"key": "finish", "n": 1, "secs": 3.2, "reuse": True, "label": "Finish: the plated dish (may repeat the hook's dish from another angle)"})
        return spec
    if kind == "travel":
        cold = 4 if L <= 90 else 6
        fixed = cold * 1.1 + 3.0 + 3.6
        broll_s = 2.2 if L <= 90 else 3.0
        talk_budget = (0.35 if L <= 90 else 0.45) * L if keep_talk else 0.0
        left = max(6.0, L - fixed)
        n_broll = max(3, round((left - min(talk_budget, left * 0.5)) / broll_s))
        return [{"key": "cold_open", "n": cold, "secs": 1.1, "label": "Cold open: the best, most exciting moments, fast"},
                {"key": "title", "n": 1, "secs": 3.0, "label": "Title shot: a wide, beautiful establishing view"},
                {"key": "groups", "n": n_broll, "secs": broll_s, "talk_budget": talk_budget,
                 "label": "The trip, day by day and place by place"},
                {"key": "outro", "n": 1, "secs": 3.6, "label": "Ending: a calm, reflective wide shot (sunset, view, leaving)"}]
    return []


def travel_groups(items: list[dict]) -> list[dict]:
    """Day/place groups in filming order. A new group starts on a new local day or place."""
    timed = sorted([x for x in items if x.get("t") is not None and x.get("day")], key=order_key)
    # The trip is the longest run of days with footage no more than 2 days apart; a photo
    # dated years away (an old picture, a wrong camera clock) gets no day of its own
    # (2026-12-01 test: seven one-photo "days" before the trip).
    days_all = sorted({x["day"] for x in timed})
    runs, cur = [], []
    for d in days_all:
        if cur and (datetime.fromisoformat(d) - datetime.fromisoformat(cur[-1])).days > 2:
            runs.append(cur)
            cur = []
        cur.append(d)
    if cur:
        runs.append(cur)
    weight = {d: sum(1 for x in timed if x["day"] == d) for d in days_all}
    trip = set(max(runs, key=lambda r: sum(weight[d] for d in r))) if runs else set()
    stray = [x for x in timed if x["day"] not in trip]
    timed = [x for x in timed if x["day"] in trip]
    untimed = sorted([x for x in items if x not in timed], key=order_key)
    del stray
    if not timed:
        return [{"g": 1, "day": None, "place": None, "ids": [x["id"] for x in untimed], "card": ""}]
    days = []
    for x in timed:
        if x.get("day") and x["day"] not in days:
            days.append(x["day"])
    groups: list[dict] = []
    for x in timed:
        key = (x.get("day"), x.get("place") or "")
        if groups and (groups[-1]["day"], groups[-1]["place"] or "") == key:
            groups[-1]["ids"].append(x["id"])
        elif groups and not x.get("place") and groups[-1]["day"] == x.get("day"):
            groups[-1]["ids"].append(x["id"])          # no GPS on this one: stays with its day
        else:
            groups.append({"day": x.get("day"), "place": x.get("place"), "ids": [x["id"]]})
    # Tiny groups (one or two items between two visits to the same place) fold into a neighbour.
    merged: list[dict] = []
    for g in groups:
        if merged and len(g["ids"]) <= 1 and merged[-1]["day"] == g["day"]:
            merged[-1]["ids"] += g["ids"]
        else:
            merged.append(g)
    if untimed:
        merged[-1]["ids"] += [x["id"] for x in untimed]
    multi_day = len(days) > 1
    for i, g in enumerate(merged):
        g["g"] = i + 1
        dn = days.index(g["day"]) + 1 if g.get("day") in days else None
        bits = []
        if multi_day and dn:
            bits.append(f"Day {dn}")
        if g.get("place"):
            bits.append(g["place"])
        # A place card only when something changes: a new day or a new place.
        prev = merged[i - 1] if i else None
        new = prev is None or prev["day"] != g["day"] or (prev.get("place") or "") != (g.get("place") or "")
        g["card"] = " · ".join(bits) if new and bits else ""
        g["dayn"] = dn
    return merged


def _catalogue_lines(items: list[dict], ids: set | None = None, show_time: bool = False) -> list[str]:
    lines = []
    for x in items:
        if ids is not None and x["id"] not in ids:
            continue
        bits = [x["id"], "photo" if x["kind"] == "photo" else f"{x['seconds']:.1f}s", x.get("shot") or "?",
                f"q{x['quality']} i{x['interest']}"]
        if x.get("must"):
            bits.append("MUST")
        if x.get("roles"):
            bits.append("roles: " + ",".join(x["roles"][:5]))
        if x.get("subject"):
            bits.append(f"subject: {x['subject']}")
        if show_time and x.get("order") is not None:
            bits.append(f"filmed #{x['order']}")
        if x.get("place"):
            bits.append(f"at {x['place']}")
        line = " | ".join(bits) + f" | {x.get('what') or '(not described)'}"
        if x.get("talk"):
            line += f" | SAYS: \"{_short(x.get('says') or '', 140)}\""
        if x.get("problems"):
            line += f" | problems: {', '.join(x['problems'])}"
        lines.append(line)
    return lines


COMMON_RULES = """\
Rules for every kind:
- Use ONLY ids from the catalogue, exactly as written (V3.2, V3.t1, P4). Never the same id twice,
  unless a slot says it may repeat.
- Prefer quality >= 5 and interest >= 5; skip moments with problems (blurry, shaky, dark) when
  anything else fits. Every MUST id has to appear.
- T ids (V<n>.t<k>) are someone SPEAKING; use them only in slots that allow talking.
- Neighbouring shots come from DIFFERENT files (V3.x then V5.x) whenever something else fits:
  two moments of one clip in a row look like one jumpy shot.
- Follow the person's brief: what they want left out never appears.
- Answer with the JSON asked for and nothing else. Keep captions short and plain."""

PRODUCT_RULES = """\
You are the editor of a short PRODUCT VIDEO (an ad / product showcase) made from the seller's own
footage. You get the slots in screen order with how many shots each needs, and a catalogue of
moments. Pick the shots for each slot:
- hook: the most eye-catching MOVING shot of the product (a reveal, a pour, a spin, hands using
  it). The product must be clearly visible.
- hero: the sharpest, best-lit, centred shot of the product alone (roles product_closeup).
- feature slots: shots that SHOW that feature (a lid closing for "leak-proof lid"). If no shot
  shows it, the closest close-up of the product.
- in_use: hands using it, unboxing, lifestyle.
- end: a calm, clean shot of the product for the end card (may repeat the hero id).
- talk (if present): a T id where someone speaks about the product, else leave it empty.
- captions: ONLY when the person gave no features: for each feature slot, a 2-4 word label of
  what is VISIBLE in your shot ("The lid", "Matte finish"). Never a claim, number, price or promise.
""" + COMMON_RULES

RECIPE_RULES = """\
You are the editor of a short RECIPE VIDEO made from the cook's own footage.
- hook: the FINISHED dish at its most appetising (plated, a pour, a cut, steam). Roles
  food_finished / plated_dish.
- ingredients: the shot where the ingredients are laid out (roles ingredients / food_raw).
- steps: group the cooking moments into steps, IN THE ORDER THEY WERE FILMED ("filmed #" in the
  catalogue goes up with time): chopping before frying before simmering before plating. Give each
  step a short caption of what happens ("Fry the onions until golden"). If the cook's recipe is
  given, use ITS words for the captions and follow its order; never add quantities or times that
  are not in it. 1-3 shots per step.
- finish: the plated dish (may repeat the hook's id if nothing else shows the dish).
- ingredient_labels: up to 6 ingredients you can SEE in the ingredients shot, no quantities
  (skip it when the recipe is given -- the studio uses the recipe's list).
""" + COMMON_RULES

TRAVEL_RULES = """\
You are the editor of a TRAVEL VLOG made from the traveller's own footage. The trip is already
split into groups (day / place) in the order it was filmed; the studio puts a place card on each.
- cold_open: the most exciting, beautiful moments, fast (action, views, faces). Take them from
  DIFFERENT groups and NOT the ending shot.
- title: a wide, beautiful establishing view for the trip title.
- groups: for each group, pick its shots: start with a wide establishing view of the place when
  there is one, then the best moments of it. Use ONLY ids listed under that group.
  Where talking is allowed, include T ids (the traveller speaking) that say something worth
  hearing -- a reaction, a tip, what they are doing; skip filler ("um, so yeah").
- outro: a calm, reflective wide shot (a sunset, a view, leaving) from late in the trip.
""" + COMMON_RULES


def schema_for(kind: str, spec: list[dict], groups: list[dict] | None = None) -> dict:
    ids = {"type": "array", "items": {"type": "string"}}
    props: dict = {"title": {"type": "string"}, "note": {"type": "string"}}
    req = ["title", "note"]
    if kind == "product":
        for s in spec:
            props[s["key"]] = ids
            req.append(s["key"])
        props["captions"] = {"type": "array", "items": {"type": "string"}}
    elif kind == "recipe":
        props.update(hook=ids, finish=ids, ingredients=ids,
                     ingredient_labels={"type": "array", "items": {"type": "string"}},
                     steps={"type": "array", "items": {"type": "object", "properties": {
                         "caption": {"type": "string"}, "ids": ids}, "required": ["caption", "ids"]}})
        req += ["hook", "steps", "finish"]
    elif kind == "travel":
        props.update(cold_open=ids, title_shot=ids, outro=ids,
                     groups={"type": "array", "items": {"type": "object", "properties": {
                         "g": {"type": "integer"}, "ids": ids}, "required": ["g", "ids"]}})
        req += ["cold_open", "title_shot", "groups", "outro"]
    return {"type": "object", "properties": props, "required": req}


def prompt_for(kind: str, ans: dict, brief: str, spec: list[dict], items: list[dict],
               groups: list[dict] | None, keep_talk: bool) -> tuple[str, str]:
    """(system, user) for the planner."""
    lines = [f"The person's brief: {brief or '(none)'}"]
    if kind == "product":
        lines.append(f"Product: {ans.get('name') or '(not named)'}")
        feats = ans.get("features") or []
        lines.append("Features the seller gave: " + ("; ".join(f'"{f}"' for f in feats) if feats else
                                                    "none -- write visible-only labels in captions"))
        lines.append("\nSlots (JSON key: shots needed -- what):")
        for s in spec:
            lines.append(f"  {s['key']}: {s['n']} -- {s['label']}")
        lines.append("\nCatalogue:")
        lines += _catalogue_lines([x for x in items if keep_talk or not x.get("talk")])
        return PRODUCT_RULES, "\n".join(lines)
    if kind == "recipe":
        st = next(s for s in spec if s["key"] == "steps")
        lines.append(f"Dish: {ans.get('dish') or '(not named)'}")
        rec = (ans.get("recipe") or "").strip()
        lines.append("The cook's recipe:\n" + rec if rec else "No recipe given: write captions from what is visible.")
        lines.append(f"\nSlots: hook 1 shot; ingredients 1 shot (if there is such a shot); steps: about "
                     f"{st['steps']} steps, {st['n']} shots in all; finish 1 shot.")
        lines.append("Talking (T ids) " + ("MAY be used in steps: the cook explains as they go." if st.get("talk_ok")
                                          else "is NOT used: music only."))
        lines.append("\nCatalogue (filmed # = the order it was filmed in):")
        lines += _catalogue_lines([x for x in items if st.get("talk_ok") or not x.get("talk")], show_time=True)
        return RECIPE_RULES, "\n".join(lines)
    if kind == "travel":
        gs = next(s for s in spec if s["key"] == "groups")
        lines.append(f"Trip: {ans.get('title') or '(untitled)'}")
        lines.append(f"Slots: cold_open {spec[0]['n']} shots; title_shot 1; groups: {gs['n']} shots in all "
                     f"(more for the richer groups, at least 1 each); outro 1.")
        lines.append("Talking (T ids): " + (f"allowed in groups, about {gs['talk_budget']:.0f} s in all."
                                            if keep_talk else "NOT used."))
        by = {x["id"]: x for x in items}
        for g in groups or []:
            lines.append(f"\nGROUP {g['g']}" + (f" -- {g['card']}" if g.get("card") else "")
                         + f" ({len(g['ids'])} items):")
            lines += _catalogue_lines([by[i] for i in g["ids"] if i in by and (keep_talk or not by[i].get("talk"))])
        return TRAVEL_RULES, "\n".join(lines)
    raise ValueError(kind)


# =========================================================================== planning: answers -> shots

def _pick(ids, known: dict, used: set, n: int, allow_talk: bool, reuse: bool = False) -> list[str]:
    out = []
    for x in ids or []:
        x = str(x).strip().upper().replace(".T", ".t")
        if x not in known or (x in used and not reuse) or x in out:
            continue
        if known[x].get("talk") and not allow_talk:
            continue
        out.append(x)
        if len(out) >= n:
            break
    return out


def _best(pool: list[dict], used: set, n: int, want=(), avoid_talk=True, key=None) -> list[str]:
    cands = [x for x in pool if x["id"] not in used and (not avoid_talk or not x.get("talk"))
             and not _overlaps_used(x, pool, used)]
    if want:
        hit = [x for x in cands if has(x, *want)]
        cands = hit + [x for x in cands if x not in hit]
    cands.sort(key=key or (lambda x: -(x["score"] + (2 if want and has(x, *want) else 0) + (3 if x.get("must") else 0))))
    return [x["id"] for x in cands[:n]]


def _overlaps_used(x: dict, pool: list[dict], used: set) -> bool:
    """A talk piece and a moment of the same stretch of the same clip are the same footage."""
    if x["kind"] != "video":
        return False
    for y in pool:
        if y["id"] in used and y["media"] == x["media"] and y["kind"] == "video" and \
                min(y["to"], x["to"]) - max(y["from"], x["from"]) > 0.6:
            return True
    return False


def _diversify(shots: list[dict], items: list[dict], used: set) -> None:
    """Two moments of the same clip back to back read as one jumpy shot. An uncaptioned shot
    next to one from its own file is swapped for the best unused moment from another file
    (captioned shots stay: their picture was chosen to show the caption)."""
    known = {x["id"]: x for x in items}
    for k in range(1, len(shots)):
        a, b = known[shots[k - 1]["id"]], known[shots[k]["id"]]
        if a["media"] != b["media"] or shots[k].get("caption") or shots[k].get("talk"):
            continue
        nxt = known[shots[k + 1]["id"]]["media"] if k + 1 < len(shots) else None
        alt = [x for x in items if x["id"] not in used and not x.get("talk") and x["media"] not in (a["media"], nxt)
               and x["score"] >= b["score"] - 1.5 and not _overlaps_used(x, items, used)]
        if not alt:
            continue
        best = max(alt, key=lambda x: x["score"] + (1 if set(x.get("roles") or []) & set(b.get("roles") or []) else 0))
        used.discard(b["id"])
        used.add(best["id"])
        shots[k]["id"] = best["id"]


def shots_from_answer(kind: str, ans: dict, out: dict, spec: list[dict], items: list[dict],
                      groups: list[dict] | None, keep_talk: bool, theme: dict) -> tuple[list[dict], list[str]]:
    """The planner's answer (or {} when it failed) -> ordered shots with captions and roles.
    Everything the model got wrong is repaired here; the second value lists what was repaired."""
    known = {x["id"]: x for x in items}
    used: set = set()
    fixes: list[str] = []
    shots: list[dict] = []

    def take(ids, n, seg, part, allow_talk=False, reuse=False, want=(), pool=None):
        got = _pick(ids, known, used, n, allow_talk, reuse)
        got = [g for g in got if reuse or not _overlaps_used(known[g], items, used - {g})]
        if len(got) < n:
            more = _best(pool or items, used | set(got), n - len(got), want)
            if more:
                fixes.append(f"{seg}: {len(more)} filled by the studio")
            got += more
        for g in got:
            used.add(g)
        return [{"id": g, "seg": seg, "part": part} for g in got]

    if kind == "product":
        feats = ans.get("features") or []
        caps = [safe_visible_caption(c) for c in (out.get("captions") or [])]
        part = 0
        shots += take(out.get("hook"), 1, "hook", "Hook", want=("product_in_use", "unboxing", "hands_at_work"))
        hero = take(out.get("hero"), 1, "hero", "Hero", want=("product_closeup",))
        if hero and ans.get("name"):
            hero[0]["caption"] = {"text": ans["name"], "style": "title"}
        shots += hero
        for s in spec:
            if s["key"] == "talk":
                t = _pick(out.get("talk"), known, used, 1, True)
                for g in t:
                    used.add(g)
                    shots.append({"id": g, "seg": "talk", "part": "In their words", "talk": True})
            if s["key"].startswith("feature"):
                i = int(s["key"][7:]) - 1
                got = take(out.get(s["key"]), s["n"], s["key"], f"Feature {i + 1}", want=("product_closeup", "hands_at_work"))
                text = feats[i] if i < len(feats) else (caps[i] if i < len(caps) else "")
                if got and text:
                    got[0]["caption"] = {"text": text, "style": "caption"}
                    for g in got[1:]:
                        g["caption"] = {"text": text, "style": "caption", "quiet": True}
                shots += got
        shots += take(out.get("in_use"), next(s["n"] for s in spec if s["key"] == "in_use"), "in_use", "In use",
                      want=("product_in_use", "unboxing", "hands_at_work"))
        _diversify(shots, items, used)
        end = _pick(out.get("end"), known, used, 1, False, reuse=True) or \
            ([hero[0]["id"]] if hero else _best(items, set(), 1, ("product_closeup",)))
        if end:
            # Name / offer / call to action -- the person's own words only. An empty offer
            # leaves its row out (the card then reads name, then the button).
            rows = [ans.get("name") or "", ans.get("offer") or "", ans.get("cta") or "Shop now"]
            shots.append({"id": end[0], "seg": "end", "part": "End card", "dim": 0.35,
                          "caption": {"text": "\n".join(rows), "style": "cta"}})
        return shots, fixes

    if kind == "recipe":
        rec = ans.get("recipe") or ""
        ing, steps_txt = recipe_lines(rec)
        st = next(s for s in spec if s["key"] == "steps")
        talky = bool(st.get("talk_ok"))
        hook = take(out.get("hook"), 1, "hook", "The dish", want=("food_finished", "plated_dish"))
        if hook and ans.get("dish"):
            hook[0]["caption"] = {"text": ans["dish"], "style": "title"}
        finish_ids = _pick(out.get("finish"), known, used, 1, False, reuse=True)
        if any(s["key"] == "ingredients" for s in spec) and (out.get("ingredients") or not out):
            # The model leaving it empty means there is no real ingredients shot (2026-12-01: the
            # filler put squid already in the wok under the ingredient list). Only when the model
            # gave no answer at all is one taken -- from the first third of what was filmed.
            early = sorted(items, key=order_key)[: max(1, len(items) // 3)]
            ingr = take(out.get("ingredients"), 1, "ingredients", "Ingredients", want=("ingredients", "food_raw"),
                        pool=early)
            labels = ing[:6] if ing else [safe_visible_caption(x) for x in (out.get("ingredient_labels") or [])][:6]
            labels = [strip_unknown_numbers(x, rec) if not ing else x for x in labels if x]
            if ingr and labels:
                ingr[0]["caption"] = {"text": "\n".join(_short(x, 30) for x in labels), "style": "label"}
        else:
            ingr = []
        # Steps: the model's grouping, then re-ordered by when each was filmed.
        groups_out = []
        n_left = st["n"]
        for stp in out.get("steps") or []:
            if not isinstance(stp, dict) or n_left <= 0:
                continue
            got = _pick(stp.get("ids"), known, used, min(3, n_left), talky)
            got = [g for g in got if not _overlaps_used(known[g], items, used)]
            if not got:
                continue
            for g in got:
                used.add(g)
            n_left -= len(got)
            groups_out.append({"caption": str(stp.get("caption") or ""), "ids": got})
        if n_left > 0:
            # Cooking moments the model left out, in filming order, as extra steps or into the
            # nearest step by time.
            pool = sorted([x for x in items if x["id"] not in used and not x.get("talk") and x["score"] >= 5
                           and has(x, "cooking_process", "food_raw", "hands_at_work")
                           and not _overlaps_used(x, items, used)], key=order_key)
            extra = pool[:n_left]
            if extra:
                fixes.append(f"steps: {len(extra)} cooking shots added by the studio")
            for x in extra:
                used.add(x["id"])
                groups_out.append({"caption": "", "ids": [x["id"]]})
        for g in groups_out:
            g["ids"].sort(key=lambda i: order_key(known[i]))
            g["first"] = order_key(known[g["ids"][0]])
        before = [g["caption"] for g in groups_out]
        groups_out.sort(key=lambda g: g["first"])
        if [g["caption"] for g in groups_out] != before:
            fixes.append("steps put back in the order they were filmed")
        # Merge caption-less extras into the step filmed just before them.
        merged: list[dict] = []
        for g in groups_out:
            if not g["caption"] and merged:
                merged[-1]["ids"] += g["ids"]
            else:
                merged.append(g)
        n_steps = len(merged)
        for k, g in enumerate(merged):
            cap = g["caption"]
            if steps_txt:
                # The cook's own words: the k-th recipe step when the counts line up, else the
                # recipe step whose words overlap the model's caption most.
                if len(steps_txt) == n_steps:
                    cap = steps_txt[k]
                else:
                    words = set(re.findall(r"[a-zA-Zऀ-ॿ]{3,}", cap.lower()))
                    best = max(steps_txt, key=lambda s: len(words & set(re.findall(r"[a-zA-Zऀ-ॿ]{3,}", s.lower()))))
                    cap = best if words else steps_txt[min(k, len(steps_txt) - 1)]
            else:
                cap = strip_unknown_numbers(cap, "")
            cap = re.sub(r"^\s*(?:step\s*)?\d{1,2}[.):\-]\s*", "", cap or "").strip()
            for j, i in enumerate(g["ids"]):
                x = known[i]
                sh = {"id": i, "seg": "step", "part": f"Step {k + 1}", "talk": bool(x.get("talk")),
                      "step": k + 1}
                if j == 0 and cap:
                    sh["caption"] = {"text": f"{k + 1}. {_short(cap, 46)}", "style": "step"}
                elif cap:
                    sh["caption"] = {"text": f"{k + 1}. {_short(cap, 46)}", "style": "step", "quiet": True}
                shots.append(sh)
        steps_shots = shots
        shots = hook + ingr + steps_shots
        if not finish_ids:
            finish_ids = _best(items, used, 1, ("plated_dish", "food_finished")) or [h["id"] for h in hook]
        if finish_ids:
            shots.append({"id": finish_ids[0], "seg": "finish", "part": "Plated", "slow": True})
        return shots, fixes

    if kind == "travel":
        gs = next(s for s in spec if s["key"] == "groups")
        cold_n = spec[0]["n"]
        outro_ids = _pick(out.get("outro"), known, used, 1, False)
        late = [x for x in sorted(items, key=order_key)][-max(3, len(items) // 4):]
        if not outro_ids:
            outro_ids = _best(late, used, 1, ("nature_view", "establishing_wide", "landmark"))
        for g in outro_ids:
            used.add(g)
        title_ids = take(out.get("title_shot"), 1, "title", "Title", want=("establishing_wide", "aerial", "landmark", "nature_view"))
        if title_ids and ans.get("title"):
            title_ids[0]["caption"] = {"text": ans["title"], "style": "title"}
        # Group shot counts: the model's choice per group, capped to what the group has.
        answer = {int(g.get("g", 0)): g.get("ids") or [] for g in out.get("groups") or [] if isinstance(g, dict)}
        n_total = gs["n"]
        weights = [max(1.0, sum(1 for i in g["ids"] if known.get(i, {}).get("score", 0) >= 5)) ** 0.5 for g in groups or []]
        share = [max(1, round(n_total * w / max(1e-6, sum(weights)))) for w in weights]
        talk_left = gs.get("talk_budget", 0.0)
        body: list[dict] = []
        group_picks: list[tuple[dict, list[str]]] = []
        for g, n in zip(groups or [], share):
            pool = [known[i] for i in g["ids"] if i in known]
            allow = set(g["ids"])
            mine = [i for i in answer.get(g["g"], []) if str(i).strip().upper().replace(".T", ".t") in allow]
            picked = []
            for i in _pick(mine, known, used, n + 3, keep_talk):
                x = known[i]
                if x.get("talk"):
                    if talk_left < min(4.0, x["seconds"]) or _overlaps_used(x, items, used):
                        continue
                    talk_left -= x["seconds"]
                elif sum(1 for p in picked if not known[p].get("talk")) >= n:
                    continue
                elif _overlaps_used(x, items, used):
                    continue
                picked.append(i)
                used.add(i)
            if sum(1 for p in picked if not known[p].get("talk")) < min(n, 1) or not picked:
                more = _best(pool, used, max(1, n - len(picked)), ("establishing_wide", "landmark", "nature_view"))
                for m in more:
                    used.add(m)
                picked += more
                if more:
                    fixes.append(f"group {g['g']}: {len(more)} filled by the studio")
            if keep_talk and talk_left >= 4.0 and not any(known[p].get("talk") for p in picked):
                # The model left out this group's talking (or did not answer): the clearest
                # piece of it goes in, if the talk budget allows.
                tk = sorted([x for x in pool if x.get("talk") and x["id"] not in used and
                             x["seconds"] <= talk_left and not _overlaps_used(x, items, used)],
                            key=lambda x: -(x["interest"] + min(4.0, len((x.get("says") or "").split()) / 6)))
                if tk:
                    picked.append(tk[0]["id"])
                    used.add(tk[0]["id"])
                    talk_left -= tk[0]["seconds"]
            group_picks.append((g, picked))
        # Cold open (before any top-up, so it has moments to choose from): the model's picks,
        # then the best of the rest; never the ending.
        cold = []
        for i in _pick(out.get("cold_open"), known, used, cold_n, False):
            cold.append(i)
        if len(cold) < cold_n:
            rest = _best(items, used | set(cold), cold_n - len(cold), ("street_life", "nature_view", "group", "selfie"),
                         key=lambda x: -(x["interest"] * 0.7 + x["quality"] * 0.3 + x.get("motion", 0) * 0.2))
            cold += rest
        for i in cold:
            used.add(i)
        # Short of the length asked for (little talking, or the model chose sparingly): top up
        # with the best unused moments, one at a time, into the group that has the most left.
        def est() -> float:
            body_s = sum(known[i]["seconds"] if known[i].get("talk") else gs["secs"]
                         for _, ps in group_picks for i in ps)
            return spec[0]["n"] * spec[0]["secs"] + 3.0 + 3.6 + body_s
        target = sum(s_["n"] * s_["secs"] for s_ in spec) + gs.get("talk_budget", 0.0)
        shares = {g["g"]: n for g, n in zip(groups or [], share)}
        while est() < target * 0.92:
            best_g, best_x = None, None
            for g, ps in group_picks:
                left = [known[i] for i in g["ids"] if i in known and i not in used and not known[i].get("talk")
                        and known[i]["score"] >= 5 and not _overlaps_used(known[i], items, used)]
                if not left:
                    continue
                # The day/place furthest below its share gets the next shot (2026-12-01: topping
                # up the group with the most left over gave Paris 35 s and Kyoto 7 s).
                have = sum(1 for i in ps if not known[i].get("talk"))
                need = have / max(1, shares.get(g["g"], 1))
                if best_x is None or need < best_x[1]:
                    best_g, best_x = (g, ps), (max(left, key=lambda x: x["score"]), need)
            if best_g is None:
                break
            best_g[1].append(best_x[0]["id"])
            used.add(best_x[0]["id"])
            fixes.append(f"group {best_g[0]['g']}: +1 to reach the length")
        for g, picked in group_picks:
            if not picked:
                continue
            picked.sort(key=lambda i: order_key(known[i]))
            # The place card goes on the widest non-talking shot near the start of the group.
            first_wide = next((i for i in picked[:3] if not known[i].get("talk") and
                               has(known[i], "establishing_wide", "aerial", "landmark", "nature_view")), None)
            if first_wide and picked[0] != first_wide:
                picked.remove(first_wide)
                picked.insert(0, first_wide)
            name = g.get("card") or ""
            for j, i in enumerate(picked):
                x = known[i]
                sh = {"id": i, "seg": "group", "part": name or (f"Part {g['g']}"), "g": g["g"],
                      "talk": bool(x.get("talk"))}
                if j == 0 and name and not x.get("talk"):
                    sh["caption"] = {"text": name, "style": "place"}
                body.append(sh)
        cold_shots = [{"id": i, "seg": "cold", "part": "Cold open"} for i in cold]
        shots = cold_shots + title_ids + body
        if outro_ids:
            shots.append({"id": outro_ids[0], "seg": "outro", "part": "Ending", "slow": True})
        return shots, fixes
    return [], fixes


# =========================================================================== timing

def lay(kind: str, shots: list[dict], spec: list[dict], items: list[dict], beats: list[float],
        theme: dict, speedups: bool) -> list[dict]:
    """In/out points and lengths for every shot; cuts snapped to the beat when there is music.
    Talking keeps its own length (never cut mid-sentence) and is never sped up."""
    known = {x["id"]: x for x in items}
    secs_of = {s["key"]: s.get("secs", 2.5) for s in spec}
    out, t = [], 0.0
    for k, sh in enumerate(shots):
        it = known[sh["id"]]
        seg = sh["seg"]
        want = secs_of.get({"cold": "cold_open", "group": "groups", "step": "steps"}.get(seg, seg), 2.5)
        if sh.get("talk"):
            d = it["seconds"]
            a, speed = it["from"], 1.0
        elif it["kind"] == "photo":
            d, a, speed = want * (1.1 if seg in ("title", "outro", "finish") else 1.0), 0.0, 1.0
        else:
            room = it["to"] - it["from"]
            speed = 1.0
            # Only food changing in a pan or pot is sped up (stirring, simmering); chopping at 6x
            # looked frantic in the 2026-12-01 test cut.
            if speedups and seg == "step" and "cooking_process" in (it.get("roles") or []) and \
                    not set(it.get("roles") or []) & {"food_raw", "hands_at_work"} and not it.get("loud_speech"):
                long_room = (it.get("take_to") or it["to"]) - it["from"]
                if long_room / want >= 2.5:
                    speed = round(min(5.0, long_room / want), 2)
                    room = long_room
            d = min(want, room / speed)
            c = (it.get("best_from", it["from"]) + it.get("best_to", it["to"])) / 2
            span = d * speed
            a = max(it["from"], min(c - span * 0.45, it["from"] + room - span)) if speed == 1.0 else it["from"]
        out.append({**sh, "item": it, "in": round(a, 3), "seconds": round(max(0.6, d), 3), "speed": speed,
                    "start": t})
        t += out[-1]["seconds"]
    # Beat snapping: each cut moves to the nearest beat, within a third of the shot's length;
    # a cut after talking only moves later (never into the sentence).
    if beats:
        t = 0.0
        for k, sh in enumerate(out):
            end = t + sh["seconds"]
            if k < len(out) - 1:
                lo = t + max(0.6, sh["seconds"] * 0.67)
                hi = end + sh["seconds"] * 0.34
                if sh.get("talk"):
                    lo, hi = end, end + 0.7
                near = [b for b in beats if lo <= b <= hi]
                if near:
                    b = min(near, key=lambda x: abs(x - end))
                    it = sh["item"]
                    if it["kind"] == "video" and not sh.get("talk"):
                        room = ((it.get("take_to") or it["to"]) if sh["speed"] > 1 else it["to"]) - sh["in"]
                        if (b - t) * sh["speed"] <= room + 0.01:
                            end = b
                    else:
                        end = b
            sh["start"] = round(t, 3)
            sh["seconds"] = round(end - t, 3)
            t = end
    else:
        t = 0.0
        for sh in out:
            sh["start"] = round(t, 3)
            t += sh["seconds"]
    for sh in out:
        it = sh["item"]
        if it["kind"] == "video":
            sh["out"] = round(sh["in"] + sh["seconds"] * sh["speed"], 3)
        else:
            sh["out"] = 0
    # Transitions: the theme's at a new part, plain cuts inside one.
    for k, sh in enumerate(out):
        new_part = k == 0 or out[k - 1]["part"] != sh["part"]
        sh["tin"] = theme.get("part_tin", "cut") if new_part and k > 0 else theme.get("tin", "cut")
        if sh.get("talk") and sh["tin"] in ("zoom", "whip"):
            sh["tin"] = "cut"
    for k, sh in enumerate(out[:-1]):
        sh["tout"] = out[k + 1]["tin"] if out[k + 1]["tin"] in ("dip", "flash_soft") else "cut"
    return out


def month_year(items: list[dict]) -> str:
    ts = sorted(x["taken"] for x in items if x.get("taken"))
    if not ts:
        return ""
    try:
        return datetime.fromisoformat(ts[len(ts) // 2]).strftime("%B %Y")
    except ValueError:
        return ""


def suggest_kind(items: list[dict], places: int, days: int) -> tuple[str, str]:
    """(kind, why) from what the footage shows."""
    strong = [x for x in items if x["score"] >= 6] or [x for x in items if x["score"] >= 5] or items
    n = max(1, len(strong))
    food = sum(1 for x in strong if has(x, "cooking_process", "food_finished", "plated_dish", "ingredients", "food_raw"))
    prod = sum(1 for x in strong if has(x, "product_closeup", "product_in_use", "unboxing"))
    if food / n >= 0.4:
        return "recipe", f"{food} of {n} strong moments show cooking or food"
    if prod / n >= 0.4:
        return "product", f"{prod} of {n} strong moments are close-ups of a product"
    if places >= 2 or days >= 2:
        bits = []
        if places >= 2:
            bits.append(f"{places} places")
        if days >= 2:
            bits.append(f"{days} days")
        return "travel", "filmed over " + " and ".join(bits)
    return "montage", "a mix of moments: a montage cut to music suits it"


def planner_brief() -> str:
    """For the ASSISTANT (both thinking models): how to handle a request for one of the kinds."""
    return """\
KINDS OF FOOTAGE VIDEO (make_cut kind=...). Pick from what the person says; if unsure, use the
studio's suggestion from footage_overview and say why in one line:
- montage: "a video of our trip/party/day", "cut it to music", memories, highlights.
- product: "an ad", "a product video", "for my shop/Instagram/Amazon", unboxing, a reel to sell.
  Ask (ONE round, only what is missing): the product name; up to 3 features to show; the price or
  offer and the call to action; where it will run (social 9:16 ~20 s / shop 1:1 ~30 s /
  marketplace 16:9 ~45 s). Pass them as answers {name, features[], offer, cta, where}. NEVER make
  up a feature, a claim or a price: if they give none, leave them empty.
- recipe: "a cooking video", "recipe reel", "how I made X". Ask the dish name and quick (music +
  captions) or talk (keep their voice); offer to paste the recipe so captions follow it. answers
  {dish, style: quick|talk, recipe}.
- travel: "travel vlog", "our trip day by day", "vlog". Ask the trip title (suggest one from the
  places and month in footage_overview) and whether to keep their talking (default yes when the
  footage has speech). answers {title, talk}. Lengths 60 (Reel), 180, 300 (YouTube).
TEMPLATES (2026-12-01): the style layer over a cut -- colour grade, effects tied to the music
(flash, zoom punch, shake, glitch, zap, colour split, speed ramps, B&W hits), transitions, text
style, overlays (grain, VHS, letterbox, frames) and sound effects. make_cut theme=<template id>
picks one up front (auto: product=clean, recipe=fresh, travel=adventure, montage from the brief);
on a finished cut set_cut_look template=<id> restyles it WITHOUT re-cutting (CPU, seconds, same
moments and music). list_templates shows them (built-in ids: natural energetic cinematic nostalgic
dreamy chill fun clean adventure fresh velocity glitch_drop zap punch_zoom photo_dump aesthetic
y2k_vhs travel_recap neon_night bw_drama party_strobe mini_vlog). When the person wants something
none of these give, or names a trend, design_template writes new ones from their words; tell them
they can preview each on their own video in the Templates gallery. Never copy a trending song.
REUSE (the person's choice, never automatic): footage_library lists their earlier footage (already
watched), songs and studio clips; offer them when they fit ("use the song from your Goa video?")
and import only what they pick. make_cut music=last keeps the last cut's song; music=write
always writes a NEW one -- ask which they want when a cut already has a written song.
After a cut, captions and speed are per shot: swap_footage caption=..., speed=...; the place
cards, product end card and recipe captions follow the person's words, so fix wording there
instead of re-cutting."""
