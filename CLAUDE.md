# Vacuum Robot – Reinforcement Learning (CS440 Lab 4)

## Project goal
Teach a vacuum robot to reach its recharge spot on a 4x4 grid using **Q-learning**.
The robot does NOT know the transition model (T) or the reward function (R);
it must learn only from experience (`state, action, reward, next_state`).

## Always-true rules
- Language: Python 3.11.
- Plain Python + numpy only. Ask before adding any other dependency.
- The learning agent may only use the environment's `reset()` / `step(action)` interface. It must never read `T`, `R`, or the grid directly (that would make it model-based, not Q-learning).
- Coordinates: `(x, y)`, x = column, y counts **up from the bottom**.
- Actions: N `(0,1)`, E `(1,0)`, S `(0,-1)`, W `(-1,0)`.
- Every random run sets a seed so results are reproducible.
- Every training/evaluation run prints a path log: `step, state, action, next_state, reward`.
- Code lives in `.py` modules under `src/`; training and evaluation run in notebooks under `src/`
  that import them. Commit the `.ipynb` with outputs saved.

## Environment summary
@.claude/context/environment.md

## Where more context lives
- Detailed, task-specific context is in `.claude/context/` and is loaded automatically by the
  `UserPromptSubmit` hook (`scripts/context-switcher.sh`) based on the git branch and prompt keywords.
- Specialized sub-agents live in `.claude/agents/`. Delegate focused tasks to them
  (environment, Q-learning, experiments, review) instead of doing everything in one context.
- Repeatable procedures are skills in `.claude/skills/`: `/tune` (hyperparameter sweep),
  `/render-policy` (policy and Q-value grids), `/submit-check` (Lab 5 deliverables checklist).

## Ownership
| Agent | Owns | May read `environment-dynamics.md` |
|---|---|---|
| environment-builder | `src/vacuum_env.py` (simulator + value-iteration baseline) | yes (only one) |
| qlearning-agent | `src/q_agent.py` | no |
| experiment-runner | `src/*.ipynb` | no |
| code-reviewer | nothing (read-only) | yes, to verify only |

`src/q_agent.py` is guarded by a `PreToolUse` hook (`scripts/model_free_guard.py`): edits that
touch the environment beyond `reset` / `step` / `actions` are blocked.

## Decision rule
When several solutions work, choose the simplest one that keeps the agent model-free.
