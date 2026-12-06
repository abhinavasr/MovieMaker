"""Write skills/story-studio/SKILL.md from app/agentguide.py (the one source). Run after editing the guide:
    python3 skills/build_skill.py [https://studio.abhinava.xyz]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import agentguide  # noqa: E402
base = sys.argv[1] if len(sys.argv) > 1 else "https://studio.abhinava.xyz"
out = Path(__file__).resolve().parent / "story-studio" / "SKILL.md"
out.write_text(agentguide.skill_md(base))
print(f"wrote {out} ({out.stat().st_size} bytes)")
