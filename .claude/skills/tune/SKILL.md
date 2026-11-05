---
name: tune
description: Hyperparameter sweep for the vacuum Q-learner. Use when choosing or justifying the living reward, gamma, alpha, or epsilon, or when asked to tune, sweep, or compare hyperparameters.
---
# Tune hyperparameters

Lab 5 requires choosing the living reward, gamma, alpha, and epsilon and explaining why.
This skill produces the evidence for those choices.

## Steps
1. Check that `src/vacuum_env.py` and `src/q_agent.py` exist (interfaces are pinned in
   `.claude/agents/`). If either is missing, stop and say which one.
2. Sweep one parameter at a time; everything else stays at the baseline
   (living_cost -0.04, alpha 0.5, gamma 0.9, epsilon 0.8):
   ```
   python .claude/skills/tune/sweep.py --param living_cost --values -2 -0.4 -0.04 0 1
   python .claude/skills/tune/sweep.py --param gamma --values 0.5 0.7 0.9 0.99
   python .claude/skills/tune/sweep.py --param alpha --values 0.05 0.1 0.3 0.5 0.9
   python .claude/skills/tune/sweep.py --param epsilon --values 0.05 0.2 0.5 0.8 1.0
   ```
3. Choose each value by: highest success %, then highest match with value iteration, then fewest
   steps. On a tie, prefer the more standard value.
4. Write `results/hyperparams.md`: the four tables, the chosen values, and one sentence per
   parameter tying the choice to the lecture (living reward trades risk against speed, gamma sets the
   planning horizon, alpha sets how fast new samples overwrite old estimates, epsilon balances
   exploration and exploitation).
5. Report the chosen values in at most 5 lines.

## Rules
- Do not edit `src/`. If the agent's defaults should change, say so; `qlearning-agent` owns that file.
- `living_cost` changes the optimal policy itself, so the VI match is always computed against value
  iteration for the same living cost.
- alpha and epsilon are starting values; both decay toward 0.05 per episode.
