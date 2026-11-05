# Hyperparameter choices (Lab 5)

Produced by `/tune` (`.claude/skills/tune/sweep.py`). One parameter varied at a time; others at the
baseline (living_cost -0.04, alpha 0.5, gamma 0.9, epsilon 0.8). alpha and epsilon are starting
values that decay toward 0.05 per episode. 2000 training episodes, seeds 0, 1, 2 (mean ± std);
success % over 100 greedy evaluation episodes per seed. "Matches VI %" compares the learned greedy
policy with value iteration for the same living cost and gamma.

Selection rule: highest success %, then highest VI match, then fewest steps; ties go to the more
standard value.

## Living cost

| living_cost | success % | mean steps | return (last 100) | matches VI % |
|---|---|---|---|---|
| -2 | 98 ± 1 | 7.4 | -3.93 | 90 |
| -0.4 | 98 ± 2 | 7.5 | 7.27 | 97 |
| **-0.04** | **100 ± 0** | **7.7** | **9.65** | **90** |
| 0 | 100 ± 0 | 7.8 | 9.93 | 87 |
| 1 | 0 ± 0 | 199.0 | 188.20 | 62 |

## Gamma

| gamma | success % | mean steps | return (last 100) | matches VI % |
|---|---|---|---|---|
| 0.5 | 98 ± 1 | 7.5 | 9.40 | 90 |
| 0.7 | 97 ± 1 | 7.2 | 9.58 | 100 |
| **0.9** | **100 ± 0** | **7.7** | **9.65** | **90** |
| 0.99 | 100 ± 0 | 7.8 | 9.68 | 90 |

## Alpha (start)

| alpha | success % | mean steps | return (last 100) | matches VI % |
|---|---|---|---|---|
| 0.05 | 99 ± 1 | 7.6 | 9.61 | 85 |
| 0.1 | 100 ± 0 | 7.9 | 9.64 | 74 |
| 0.3 | 97 ± 2 | 7.4 | 9.65 | 95 |
| **0.5** | **100 ± 0** | **7.7** | **9.65** | **90** |
| 0.9 | 100 ± 0 | 7.8 | 9.68 | 85 |

## Epsilon (start)

| epsilon | success % | mean steps | return (last 100) | matches VI % |
|---|---|---|---|---|
| 0.05 | 91 ± 6 | 7.8 | 8.38 | 69 |
| 0.2 | 100 ± 0 | 7.7 | 9.70 | 72 |
| 0.5 | 100 ± 0 | 7.8 | 9.71 | 79 |
| **0.8** | **100 ± 0** | **7.7** | **9.65** | **90** |
| 1.0 | 98 ± 2 | 7.7 | 9.62 | 90 |

## Chosen values

| Parameter | Value | Why |
|---|---|---|
| living_cost | -0.04 | The living reward trades risk against speed: a small cost keeps the robot heading to the recharge spot along the safe route, a large cost (-2) makes it rush past the trap and lose successes, and a positive reward (+1) makes living better than finishing, so it never ends the episode (0% success). |
| gamma | 0.9 | Gamma sets the planning horizon: 0.9 is long enough for the +10 at the recharge spot to reach the start (~7 steps away) and gives 100% success; 0.99 ties on success and VI match but needs slightly more steps. |
| alpha | 0.5 | Alpha sets how fast new samples overwrite old estimates: 0.5 learns quickly early and then decays to 0.05 to average out the stochastic transitions; it ties for 100% success with the best VI match among those values. |
| epsilon | 0.8 | Epsilon balances exploration and exploitation: starting high explores off-route squares enough to match value iteration (90% vs 69–79% for lower starts), then decays to 0.05 so the agent exploits what it learned. |

All four choices equal the current agent defaults, so `src/q_agent.py` needs no change.
The remaining VI mismatches are rarely visited cells in column 0, off the greedy path.
