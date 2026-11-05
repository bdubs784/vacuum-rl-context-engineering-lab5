"""Deliverables checklist for the /submit-check skill (Lab 5). Prints PASS/FAIL per item."""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GROUP_FILE = "group_23.txt"


def read(rel):
    path = ROOT / rel
    return path.read_text(encoding="utf-8") if path.exists() else ""


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def notebooks_executed():
    """Every notebook in src/ has all code cells executed and at least one saved output."""
    notebooks = list((ROOT / "src").glob("*.ipynb"))
    if not notebooks:
        return False
    for nb in notebooks:
        cells = [c for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]
                 if c["cell_type"] == "code" and "".join(c["source"]).strip()]
        if not cells or any(c.get("execution_count") is None for c in cells):
            return False
        if not any(c.get("outputs") for c in cells):
            return False
    return True


settings = json.loads(read(".claude/settings.json") or "{}")
checks = [
    ("README has a run / usage section", bool(re.search(r"^#+ .*\b(run|usage)\b", read("README.md"), re.I | re.M))),
    (f"{GROUP_FILE} contains a repo link", "http" in read(GROUP_FILE)),
    ("src/vacuum_env.py exists", (ROOT / "src/vacuum_env.py").exists()),
    ("src/q_agent.py exists", (ROOT / "src/q_agent.py").exists()),
    ("seeds used in src code", all("seed" in read(f"src/{f}") for f in ("vacuum_env.py", "q_agent.py"))),
    ("notebooks executed with saved outputs", notebooks_executed()),
    ("results/hyperparams.md exists (run /tune)", (ROOT / "results/hyperparams.md").exists()),
    ("feature: hooks", bool(settings.get("hooks"))),
    ("feature: sub-agents", any((ROOT / ".claude/agents").glob("*.md"))),
    ("feature: skills", any((ROOT / ".claude/skills").glob("*/SKILL.md"))),
    ("class_context/ is not committed", not git("ls-files", "class_context")),
    ("all changes committed", not git("status", "--porcelain")),
]

failed = 0
for name, ok in checks:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    failed += not ok
print(f"\n{len(checks) - failed}/{len(checks)} passed")
