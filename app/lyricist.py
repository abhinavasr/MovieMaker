"""Song lyrics written by the studio's own model, and checked before anything is sung.

2026-12-12, the owner chose this after a Batiyao test: "a happy Hindi song about my dog Bruno"
(task describe) came back with abusive, sexual Hindi lyrics that never mentioned a dog. ACE-Step's
own 4B composer wrote them; in Hindi it ignored the subject both times it was tried. Now:

* write(): qwen4 (cfg.PLANNER_MODEL, the model every studio sub-agent uses) writes the lyrics
  and a style line from the person's description, in the language asked for, in that language's
  own script, family-safe and about what was asked.
* check(): a second qwen4 call reads them and says whether they are family-safe, on the subject
  and in the right language. One rewrite with its complaints; then the song is refused.
* The person's OWN lyrics are never rewritten or checked here -- only model-written ones.
"""
from __future__ import annotations

import logging

from fastapi import HTTPException

from app.config import cfg

log = logging.getLogger("studio.lyricist")

NAMES = {"en": "English", "hi": "Hindi", "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
         "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian",
         "ru": "Russian", "ar": "Arabic", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
         "mr": "Marathi", "pa": "Punjabi", "ur": "Urdu", "sa": "Sanskrit"}

RULES = """The song is for a family app used in India and everywhere else: anyone, children
included, may hear it. The lyrics MUST be clean: no sexual content, no swearing or abusive words
in any language (no Hindi gaali, no English profanity, not even mild), no slurs, no insults aimed
at anyone, no drugs or drinking, no violence. A sad or angry song is fine; vulgar is never fine."""

WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "language": {"type": "string", "enum": sorted(NAMES)},
        "title": {"type": "string"},
        "style": {"type": "string"},
        "lyrics": {"type": "string"},
    },
    "required": ["language", "title", "style", "lyrics"],
}
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "family_safe": {"type": "boolean"},
        "on_subject": {"type": "boolean"},
        "right_language": {"type": "boolean"},
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["family_safe", "on_subject", "right_language", "problems"],
}


async def _ask(system: str, user: str, schema: dict, temperature: float) -> dict:
    from app import agent
    res = await agent._ollama("/api/chat", {
        "model": cfg.PLANNER_MODEL, "stream": False, "think": False, "format": schema,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"num_ctx": 8192, "temperature": temperature, "num_predict": 1500}},
        timeout=300)
    return agent._parse_json((res.get("message") or {}).get("content", "")) or {}


def _lines_for(duration) -> str:
    s = float(duration or 0) or 120.0
    if s <= 45:
        return "one short verse and one chorus (about 8-10 lines)"
    if s <= 100:
        return "two verses and a chorus sung twice (about 16-20 lines)"
    return "two or three verses, a chorus sung two or three times, and a short bridge"


import re as _re

# The script each language is written in. 2026-12-12: qwen4 now and then leaves a stray token in
# another script inside a line ("тू же", ",sau" in Devanagari Hindi); the music model would try to
# sing it. Words in a script that is neither the song's own nor Latin-for-English are dropped.
_SCRIPT = {"hi": "\u0900-\u097F", "mr": "\u0900-\u097F", "sa": "\u0900-\u097F",
           "bn": "\u0980-\u09FF", "pa": "\u0A00-\u0A7F", "ta": "\u0B80-\u0BFF",
           "te": "\u0C00-\u0C7F", "ur": "\u0600-\u06FF", "ar": "\u0600-\u06FF",
           "ru": "\u0400-\u04FF"}


def tidy(lyrics: str, language: str | None) -> str:
    own = _SCRIPT.get(language or "")
    if not own:
        return lyrics
    # Letters of a third script (Cyrillic in Hindi) always go; Latin letters only when glued on
    # with no space (",sau") -- a name in Latin letters ("Bruno") is a real word and stays.
    third = _re.compile(rf"[^\W\d_A-Za-z{own}]+")
    glued = _re.compile(r"(?<=[^\sA-Za-z])[A-Za-z]+")
    out = []
    for line in lyrics.splitlines():
        if line.strip().startswith("["):
            out.append(line)
            continue
        line = glued.sub("", third.sub("", line)) if own != "\u0400-\u04FF" else line
        out.append(_re.sub(r" {2,}", " ", _re.sub(r"\s+([,.!?।])", r"\1", line)).rstrip())
    return "\n".join(out)


async def write(description: str, language: str | None, duration=None,
                complaints: list[str] | None = None) -> dict:
    lang = NAMES.get(language or "", "")
    system = (
        "You write song lyrics for a music model. " + RULES + "\n"
        "Write about EXACTLY what the person asked for: name the people, pets, places and "
        "things they named (a dog called Bruno is sung about by name). Keep it singable: short "
        "lines, simple words, rhymes where the language allows. Mark sections on their own "
        "lines: [Verse 1], [Chorus], [Verse 2], [Bridge], [Outro]. Write in the language asked "
        "for, in that language's own script (Hindi and Marathi in Devanagari, Bengali in "
        "Bengali script, Tamil in Tamil script, Urdu in Urdu script, and so on); if none was "
        "asked for, use the language of the description. `style` is one line for the music "
        "model: genre, instruments, mood, tempo and the singer's voice, in English. `title` is "
        "short, in the song's language.")
    user = (f"The person asked for: {description}\n"
            f"Language: {lang or 'the language of the request'}\n"
            f"Length: {_lines_for(duration)}.")
    if complaints:
        user += ("\nAn earlier draft was rejected for these reasons; fix every one:\n- "
                 + "\n- ".join(complaints))
    out = await _ask(system, user, WRITE_SCHEMA, 0.8)
    if not (out.get("lyrics") or "").strip():
        raise HTTPException(503, "the studio's lyric writer gave no lyrics; try again in a "
                                 "minute")
    return out


async def check(description: str, language: str | None, lyrics: str) -> dict:
    lang = NAMES.get(language or "", "the language of the request")
    system = ("You check song lyrics before they are sung. " + RULES + "\n"
              "Read every line, in whatever language or script it is in, including romanised "
              "Hindi. family_safe is false if ANY word or line breaks the rules above. "
              "on_subject is false if the song is not about what the person asked for (the "
              "people, pets or things they named must be in it). right_language is false if "
              "most of it is not in the language asked for. In `problems` say exactly what is "
              "wrong, quoting nothing vulgar -- describe it instead.")
    user = f"The person asked for: {description}\nLanguage: {lang}\n\nLyrics:\n{lyrics}"
    return await _ask(system, user, CHECK_SCHEMA, 0.0)


async def free_card() -> None:
    """Unload qwen4 from Ollama so the music engine can load. 2026-12-12: the first live test
    ran out of GPU memory -- ACE-Step lazy-loads its DiT + 5Hz LM right after the lyrics."""
    import asyncio
    from app import agent
    await agent._drop_27b_from_card()
    await asyncio.sleep(2)


async def lyrics_for(description: str, language: str | None, duration=None) -> dict:
    """Written and checked lyrics: {language, title, style, lyrics}. Refuses (422) when two
    drafts both fail the check, and (503) when the model cannot be reached."""
    complaints: list[str] | None = None
    for attempt in range(2):
        try:
            song = await write(description, language, duration, complaints)
            verdict = await check(description, language or song.get("language"), song["lyrics"])
        except HTTPException:
            raise
        except Exception as exc:                               # noqa: BLE001
            log.warning("lyricist unavailable: %s", exc)
            raise HTTPException(503, "the studio's lyric writer is busy; try again in a minute, "
                                     "or give your own `lyrics`")
        ok = verdict.get("family_safe") and verdict.get("on_subject") and \
            verdict.get("right_language", True)
        log.info("lyrics attempt %d for %r: safe=%s on_subject=%s language=%s",
                 attempt + 1, description[:60], verdict.get("family_safe"),
                 verdict.get("on_subject"), verdict.get("right_language"))
        if ok:
            song["lyrics"] = tidy(song["lyrics"], song.get("language") or language)
            return song
        complaints = [str(p)[:200] for p in verdict.get("problems") or []] or \
            ["not family-safe or not about what was asked"]
    raise HTTPException(422, "the studio could not write clean lyrics about that; reword the "
                             "request, or give your own `lyrics`")
