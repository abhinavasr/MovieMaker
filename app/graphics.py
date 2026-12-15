"""Motion graphics from the `graphics` container (HyperFrames templates, CPU only; 2026-12-08).

Templates live in ~/story-studio/graphics/templates and are reviewed HTML; the studio only fills
their data. title / segment / end are full-frame cards (a shot with make "graphic" and
opts.card); lower is a transparent overlay laid over a talking shot in the mix (opts.overlays).
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import httpx

from app.config import cfg

log = logging.getLogger("studio.graphics")
CARDS = ("title", "segment", "end")


def enabled() -> bool:
    return bool(cfg.GRAPHICS_URL)


def render_sync(template: str, data: dict, width: int, height: int, seconds: float,
                out: Path, alpha: bool = False) -> Path:
    """Render one template to `out` (mp4, or ProRes 4444 .mov with alpha)."""
    if not enabled():
        raise RuntimeError("motion graphics are off (STUDIO_GRAPHICS_URL is empty)")
    r = httpx.post(f"{cfg.GRAPHICS_URL}/render", timeout=240, json={
        "template": template, "data": data, "width": int(width), "height": int(height),
        "seconds": float(seconds), "fps": 24, "alpha": alpha})
    if r.status_code != 200:
        raise RuntimeError(f"graphics {template}: {r.status_code} {r.text[-300:]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(out)
    return out


def still(video: Path, at: float, out: Path) -> Path:
    """One frame of a rendered card, for the editor's picture."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, at):.2f}", "-i", str(video),
                    "-frames:v", "1", str(out)], check=True, timeout=60)
    return out
