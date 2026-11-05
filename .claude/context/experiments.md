# Experiments & Logging

## Required outputs
- Path log for at least one evaluation run per configuration:
  `step | state | action | next_state | reward | cumulative_reward`.
- Learned greedy policy printed as an arrow grid (`^ > v <`, `X` for obstacle, `.` for terminals).
- Learned Q-table or max-Q value grid.

## Experiment plan
1. Baseline: living cost -0.04, alpha 0.5 -> 0.05, gamma 0.9, epsilon 0.8 -> 0.05 (agent defaults;
   the `/tune` skill picks the final values).
2. Three living costs (e.g. -0.04, -2, +1) to see how the cost of living changes the learned policy.
3. Learning curve: reward per episode (moving average) to show convergence.
4. Success rate over 100 greedy evaluation episodes: % reaching recharge vs. trap vs. step cap.

## Rules
- Change one hyperparameter at a time.
- Fix the seed per experiment; report the seed.
- Keep notebook outputs saved so the grader does not need to rerun.
