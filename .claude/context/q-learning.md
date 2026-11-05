# Q-Learning Reference

Q-learning is **sample-based Q-value iteration**: it learns Q(s, a) from experienced
transitions without knowing T or R.

## Update rule
After taking action `a` in state `s`, observing reward `r` and next state `s'`:

```
sample   = r + gamma * max_a' Q(s', a')        # max term is 0 if s' is terminal
Q(s, a) <- (1 - alpha) * Q(s, a) + alpha * sample
```

## Hyperparameters
| Name | Role | Starting value |
|---|---|---|
| alpha | learning rate (how far each sample moves Q) | 0.5, decaying to 0.05 |
| gamma | discount on future rewards | 0.9 |
| epsilon | exploration rate for epsilon-greedy | 0.8, decaying to 0.05 |
| episodes | number of training episodes | 2000 |

These are the agent's defaults; the `/tune` skill picks the final values.

## Exploration
- Epsilon-greedy: with probability epsilon take a random action, otherwise the argmax of Q.
- Alternative from lecture: exploration function `f(u, n) = u + k / n` that favors rarely tried actions.

## Properties to mention / verify
- Q-learning converges to the optimal policy even when acting suboptimally (off-policy),
  if it explores enough and alpha decreases appropriately.
- After training, the greedy policy `pi(s) = argmax_a Q(s, a)` should be compared with the
  value-iteration policy computed with the true T and R (same grid rules) as a sanity check.
