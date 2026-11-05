# Vacuum Robot RL: Context Engineering (CS440 Lab 5)

**Group 23:** Andrew Barnett, Blaine Watkins

A vacuum robot learns to reach its recharge spot on a 4x4 grid with **Q-learning**, **without knowing
the transition model (T) or rewards (R)**. Lab 4 set up the context for an AI coding agent (Claude Code);
in Lab 5 that agent built the simulator, the Q-learner, the tests, and the experiments, using hooks,
sub-agents, and skills. The context is built on two context engineering strategies:

- **Strategy 1 – Write (persistent memory):** `CLAUDE.md`, an `@` import, and a `UserPromptSubmit`
  hook that injects task-specific context files on demand.
- **Strategy 4 – Isolate (sub-agents):** four specialized sub-agents, each with a restricted scope
  and tool set.

## Environment

```
start  0   0   0
  0    X   0   0
  0    0   0   0
  0   -1   0   10
```
Start top-left, X = obstacle, -1 = trap (terminal), 10 = recharge spot (terminal).
Moves are stochastic (80% intended, 10% each side). Shared details: `.claude/context/environment.md`;
rewards and probabilities: `.claude/context/environment-dynamics.md` (private to the environment-builder).

## Project structure

```
vacuum-rl-context-engineering/
├── CLAUDE.md                        # S1: project memory – always-loaded rules; @imports environment.md
├── README.md                        # this file
├── .claude/
│   ├── settings.json                # S1: registers the UserPromptSubmit hook
│   ├── context/                     # S1: task-specific context, loaded only when relevant
│   │   ├── environment.md           #     shared view: states, actions, allowed interface (no T or R)
│   │   ├── environment-dynamics.md  #     PRIVATE: rewards + slip probabilities, environment-builder only
│   │   ├── q-learning.md            #     update rule, alpha / gamma / epsilon, exploration
│   │   └── experiments.md           #     required logs, experiment plan, reproducibility rules
│   ├── agents/                      # S4: sub-agents (YAML frontmatter + system prompt)
│   │   ├── environment-builder.md   #     builds the simulator; only agent that knows T and R
│   │   ├── qlearning-agent.md       #     implements Q-learning through reset/step only
│   │   ├── experiment-runner.md     #     runs experiments, produces logs and tables
│   │   └── code-reviewer.md         #     read-only correctness review
│   └── skills/                      # skills: step-by-step procedures loaded only when needed
│       ├── tune/                    #     /tune: one-at-a-time sweep -> results/hyperparams.md
│       ├── render-policy/           #     /render-policy: arrow policy, Q-value grid, path log
│       └── submit-check/            #     /submit-check: Lab 5 deliverables checklist (user-only)
├── scripts/
│   ├── context-switcher.sh          # S1: picks context files by git branch + prompt keywords
│   └── model_free_guard.py          # PreToolUse hook: blocks agent code that touches T, R, or the grid
├── results/
│   └── hyperparams.md               # /tune output: sweep tables + chosen hyperparameters
└── src/
    ├── vacuum_env.py                # simulator (reset/step/actions) + value-iteration baseline
    ├── q_agent.py                   # tabular Q-learning: epsilon-greedy, train / rollout / evaluate
    ├── test_vacuum_env.py           # env tests: slips, walls, terminals, step cap, value iteration
    ├── test_q_agent.py              # agent tests: update rule, terminal vs. step cap, seeding, success
    └── experiments.ipynb            # baseline, 3 living costs, learning curve, success rates (outputs saved)
```

## How to run

Requires Python 3.11 with numpy (Jupyter to re-run the notebook). Every run is seeded (default 0).

```bash
# Tests (17)
python -m unittest src/test_vacuum_env.py src/test_q_agent.py

# Train one agent and print a path log, the learned policy, the value-iteration policy, and Q-values
python .claude/skills/render-policy/render.py --living-cost -0.04 --episodes 2000 --seed 0

# Hyperparameter sweep (one parameter at a time; results in results/hyperparams.md)
python .claude/skills/tune/sweep.py --param gamma --values 0.5 0.7 0.9 0.99

# Re-run the experiments notebook in place (outputs are already saved)
jupyter nbconvert --to notebook --execute --inplace src/experiments.ipynb
```

From Python (run inside `src/`):

```python
from vacuum_env import VacuumEnv
from q_agent import QLearningAgent, train, evaluate

env = VacuumEnv(living_cost=-0.04, seed=0)      # env step cap: 200
agent = QLearningAgent(seed=0)                  # alpha 0.5->0.05, gamma 0.9, epsilon 0.8->0.05
rewards = train(env, agent, episodes=2000)      # agent cap 199 < env cap, so env `done` = real terminal
print(evaluate(env, agent, episodes=100))       # prints a path log; {success, failure, cap, mean_steps}
```

Inside Claude Code: `/tune`, `/render-policy`, `/submit-check`.

**Results (seed 0, tuned values):** 100% of greedy episodes reach the recharge spot in ~8 steps.
The learned policy matches value iteration on every cell except 3 rarely visited cells in column 0,
which are left under-learned once exploration decays (see `src/experiments.ipynb`).

## How the context flows

1. **Every session:** Claude loads `CLAUDE.md` plus `environment.md` (via `@import`).
2. **Every prompt:** the hook runs `scripts/context-switcher.sh`, which prints only the relevant
   files from `.claude/context/`. A prompt mentioning "epsilon" loads `q-learning.md`; working on an
   `experiments/...` branch loads `experiments.md`; a prompt with nothing relevant loads nothing extra.
3. **Focused tasks:** the main agent delegates to a sub-agent in `.claude/agents/`, which starts with
   a clean context and only the tools and files its job needs.

## Why we configured it this way

**Strategy 1 – Write**
- **`CLAUDE.md` is short** because it is loaded on every request. It only holds rules that are always
  true (goal, model-free rule, coordinates, actions, seeding, logging). This avoids context overload.
- **Only `environment.md` is imported** because every task needs the states, actions, and interface.
  It deliberately leaves out the rewards and slip probabilities; those live in
  `environment-dynamics.md`, which nothing imports and the hook never loads.
- **Everything else is loaded by the hook**, by git branch and prompt keywords, so unrelated
  information never shares the window with the task at hand (avoids context confusion). A hook is
  deterministic: it runs on every prompt instead of relying on the AI to remember to read files.
- **No duplicate context:** the script never appends to `CLAUDE.md`; it prints each selected file at
  most once per prompt, so the context cannot bloat over time.

**Strategy 4 – Isolate**

| Sub-agent | Tools | Why isolated |
|---|---|---|
| environment-builder | read/write/bash | Only agent told to read `environment-dynamics.md` (T and R) |
| qlearning-agent | read/write/bash | Must stay model-free: uses only `reset()`/`step()` |
| experiment-runner | read/write/bash | Runs and reports; doesn't redesign |
| code-reviewer | read-only | Reports problems but can't silently change code |

- **Isolation enforces model-free learning.** Q-learning only works as intended if the learner does
  not know T and R. Keeping the environment and the learner in separate sub-agents makes that
  boundary part of the setup instead of something we hope the model remembers.
- **Each sub-agent prompt** gives a clear identity and scope, boundaries ("do not"), and an output
  format, following the "sweet spot" prompt guidance: clear without micromanaging.
- **In practice (Lab 5):** each file was built by its owner (environment-builder → `vacuum_env.py`,
  qlearning-agent → `q_agent.py`, experiment-runner → the notebook), then code-reviewer audited `src/`
  with read-only tools. Its findings (e.g. the step-cap vs. terminal distinction, weak value-iteration
  test) went back to the owning agent. The qlearning-agent never saw the reward values or slip
  probabilities, and still learned the value-iteration route.

## Why hooks, sub-agents, and skills

| Feature | What it is here | Why this feature (and not another) |
|---|---|---|
| **Hooks** | `UserPromptSubmit` → `context-switcher.sh`; `PreToolUse` → `model_free_guard.py` | Hooks are run by the harness, not the model, so they always fire. Context loading and the model-free rule are things we need to happen every time, not things we hope the AI remembers. |
| **Sub-agents** | 4 agents in `.claude/agents/` | Each one starts with a clean context and only its own tools and files. This keeps T and R away from the learner and stops the reviewer from editing. |
| **Skills** | `/tune`, `/render-policy`, `/submit-check` in `.claude/skills/` | Repeatable procedures with scripts, loaded only when invoked. They don't take up context the rest of the time, and they give the same steps and output every run. |

- **`PreToolUse` guard = enforcement, not advice.** The `CLAUDE.md` rule "the agent may only use
  `reset`/`step`" is just text. The guard checks every write to `src/q_agent.py` and blocks
  `env.T`, `env.R`, `env.grid`, private attributes, and simulator internals (exit code 2, with the reason
  shown to Claude). A model-based shortcut can't slip in by accident.
- **`UserPromptSubmit` switcher = right context, right time.** It loads `q-learning.md` /
  `experiments.md` only when the branch or prompt calls for them, so `CLAUDE.md` stays small.
- **Skills over prose instructions.** A sweep or a submission check has fixed steps and a fixed output
  (`results/hyperparams.md`, a PASS/FAIL list). As a script it's reproducible and cheap: only the
  short `SKILL.md` enters context, and the work runs in Python. `/tune` follows the lab's one-at-a-time
  rule and compares each run against value iteration for the same living cost. `/submit-check` is
  `disable-model-invocation: true` so only a human starts it.
- **Sub-agents over one big session.** Building, learning, experimenting, and reviewing need different
  knowledge. One shared context would either leak T and R to the learner or overload a single window.

## Setup

1. Clone this repository and install [Claude Code](https://docs.claude.com/en/docs/claude-code/overview).
2. Make the hook script executable: `chmod +x scripts/context-switcher.sh`.
   On Windows, run Claude Code from Git Bash or WSL so `bash` is available.
3. Run `claude` in the repository root. Check the hooks with `/hooks` and the sub-agents with `/agents`.
   The skills appear as `/tune`, `/render-policy`, and `/submit-check`.
