"""Agent Skills served over MCP: the Skills extension (io.modelcontextprotocol/skills, SEP-2640).

2026-12-12, the owner: expose our skills in line with Batiyao's template
(https://developer.batiyao.com/templates/SKILL.md, guide https://developer.batiyao.com/mcp.md).
Batiyao AI on a phone fits about a dozen job templates to a service's tools; a skill per job,
with `batiyao-*` keys under `metadata`, tells it the exact tools and order instead of guessing.

* One folder per job in app/skills/<name>/SKILL.md, served BYTE FOR BYTE: the digest and size in
  skills/list are of the file's raw bytes, and resources/read returns those same bytes.
* Plus the general guide, skill://story-studio/SKILL.md (agentguide.skill_md). It names the
  server's own address, so it is built per request and hashed as built.
* Every `batiyao-steps` tool must exist; check() runs at import, so a renamed tool fails loudly.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

from app import agentguide

EXTENSION = "io.modelcontextprotocol/skills"
DIR = Path(__file__).parent / "skills"
MIME = "text/markdown"


def _load() -> dict[str, bytes]:
    out = {}
    for f in sorted(DIR.glob("*/SKILL.md")):
        out[f.parent.name] = f.read_bytes()
    return out


_FILES = _load()


def frontmatter(body: bytes) -> dict:
    text = body.decode("utf-8")
    if not text.startswith("---\n"):
        raise ValueError("SKILL.md must begin with YAML frontmatter")
    return yaml.safe_load(text[4:].split("\n---\n", 1)[0]) or {}


def file_bytes(name: str) -> bytes | None:
    return _FILES.get(name)


def _all(base: str) -> dict[str, bytes]:
    return {**_FILES, agentguide.NAME: agentguide.skill_md(base).encode("utf-8")}


def _entry(name: str, body: bytes) -> dict:
    uri = f"skill://{name}/SKILL.md"
    return {"uri": uri, "frontmatter": frontmatter(body),
            "resources": [{"uri": uri, "digest": "sha256:" + hashlib.sha256(body).hexdigest(),
                           "size": len(body)}]}


def _name_of(uri) -> str:
    if not isinstance(uri, str) or not uri.startswith("skill://") or not uri.endswith("/SKILL.md"):
        raise KeyError(str(uri))
    return uri[len("skill://"):-len("/SKILL.md")]


def handle(method: str, params: dict, base: str) -> dict:
    files = _all(base)
    if method == "skills/list":
        return {"resultType": "complete", "skills": [_entry(n, b) for n, b in files.items()]}
    if method == "resources/templates/list":
        return {"resourceTemplates": []}
    if method == "resources/list":
        res = []
        for n, b in files.items():
            fm = frontmatter(b)
            res.append({"uri": f"skill://{n}/SKILL.md", "name": fm["name"],
                        "description": fm["description"], "mimeType": MIME, "size": len(b)})
        return {"resources": res}
    name = _name_of(params.get("uri"))
    if name not in files:
        raise KeyError(params.get("uri"))
    if method == "skills/get":
        return {"resultType": "complete", "skill": _entry(name, files[name])}
    # resources/read: the exact bytes that were hashed.
    return {"contents": [{"uri": f"skill://{name}/SKILL.md", "mimeType": MIME,
                          "text": files[name].decode("utf-8")}]}


def check(tools: dict[str, set[str]]) -> list[str]:
    """Problems with the job skills against the real tools {name: input names} (empty = good).

    The rules are Batiyao's (developer.batiyao.com/mcp.md, 2026-12-12 13:44): numbered steps
    that name real tools exactly, at most 5 of them; every optional input the model should use
    named in backticks; a description that says "Use when they ask"; under about 1,500
    characters. batiyao-template / batiyao-steps are gone; the optional hints must name real
    inputs."""
    problems = []
    for name, body in _FILES.items():
        fm = frontmatter(body)
        meta = fm.get("metadata") or {}
        text = body.decode("utf-8").split("\n---\n", 1)[1]
        if fm.get("name") != name:
            problems.append(f"{name}: frontmatter name {fm.get('name')!r} != folder")
        if "Use when they ask" not in fm.get("description", ""):
            problems.append(f"{name}: description lacks 'Use when they ask'")
        if len(body) > 1500:
            problems.append(f"{name}: {len(body)} bytes, over 1,500")
        if not all(isinstance(v, str) for v in meta.values()):
            problems.append(f"{name}: a metadata value is not a string")
        used = [t for t in tools if re.search(rf"\b{re.escape(t)}\b", text)]
        if not used:
            problems.append(f"{name}: names none of the tools")
        if len(used) > 5:
            problems.append(f"{name}: uses {len(used)} tools, over 5")
        inputs = set().union(*(tools[t] for t in used)) if used else set()
        for tick in set(re.findall(r"`([a-z_]+)`", text)):
            if tick not in inputs and tick not in tools and tick not in ("error", "message"):
                problems.append(f"{name}: `{tick}` is not an input of {', '.join(used)}")
        for key in ("batiyao-presets", "batiyao-leave"):
            for item in filter(None, (x.strip() for x in str(meta.get(key, "")).split(";"))):
                tool, _, field = item.split("=", 1)[0].strip().partition(".")
                if field not in tools.get(tool, ()):
                    problems.append(f"{name}: {key} names unknown input {item!r}")
        prompt = str(meta.get("batiyao-prompt", ""))
        if prompt:
            tool, _, field = prompt.split(" = ", 1)[0].strip().partition(".")
            if field not in tools.get(tool, ()):
                problems.append(f"{name}: batiyao-prompt names unknown input {prompt[:40]!r}")
    return problems
