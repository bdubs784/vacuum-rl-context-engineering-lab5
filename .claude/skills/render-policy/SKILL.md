---
name: render-policy
description: Show what the vacuum agent learned - greedy policy as an arrow grid, per-action Q-values per cell, a greedy path log, and the value-iteration policy for comparison. Use when showing results, preparing the demo video, or checking a trained agent.
---
# Render the learned policy

Text-only visuals in the style of the lecture's gridworld demo (no plotting dependency).

## Quick demo (trains a fresh agent)
```
python .claude/skills/render-policy/render.py --living-cost -0.04 --episodes 2000 --seed 0
```
Prints, in order: one greedy evaluation path log, the learned arrow policy, the value-iteration
policy for the same living cost, and the Q-value grid.

## From a notebook (render an agent you already trained)
```python
import sys; sys.path.append("../.claude/skills/render-policy")
from render import policy_grid, q_grid
print(policy_grid(agent.greedy_policy()))
print(q_grid(agent.q))
```

## Reading the output
- Top row is y = 3 (the start (0, 3) is the top-left cell).
- `^ > v <` = N E S W; `X` = obstacle; `.` = no learned action (terminal or never visited).
- In the Q-value grid each cell shows N on top, W and E in the middle, S at the bottom.
- If the learned and value-iteration policies differ, point out which cells and suggest
  more episodes or a different epsilon. Do not change `src/` code from this skill.
