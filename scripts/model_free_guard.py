"""model_free_guard.py  (PreToolUse hook – enforces the model-free boundary)

Runs before every Write/Edit/MultiEdit via .claude/settings.json. If the target is the
learning agent (src/q_agent.py), the new code may only touch the environment through its
public interface: env.reset(), env.step(), env.actions(). Anything else (env.T, env.R,
env.grid, private attributes, importing the simulator, the private dynamics file) is blocked.

Exit code 2 blocks the tool call; stderr is shown to Claude so it can fix the code.
"""
import json
import re
import sys

AGENT_FILE = "src/q_agent.py"
ALLOWED = {"reset", "step", "actions"}

payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
tool_input = payload.get("tool_input", {})
path = tool_input.get("file_path", "").replace("\\", "/")
if not path.endswith(AGENT_FILE):
    sys.exit(0)

# Only the text being written can introduce a violation.
new_code = "\n".join(
    [tool_input.get("content", ""), tool_input.get("new_string", "")]
    + [edit.get("new_string", "") for edit in tool_input.get("edits", [])]
)

problems = sorted({f"env.{attr}" for attr in re.findall(r"\benv\.(\w+)", new_code)
                   if attr not in ALLOWED})
if re.search(r"\b(getattr|vars)\(\s*(self\.)?env\b", new_code):
    problems.append("getattr/vars on env")
if re.search(r"^\s*(from|import)\s+\S*vacuum_env", new_code, re.M):
    problems.append("import of vacuum_env")
if re.search(r"environment[-_]dynamics", new_code):
    problems.append("environment-dynamics.md")

if problems:
    print(f"Blocked: {AGENT_FILE} must stay model-free (only env.reset/step/actions). "
          f"Found: {', '.join(problems)}", file=sys.stderr)
    sys.exit(2)
