"""Model-free tabular Q-learning for the vacuum robot.

The agent touches the environment only through env.reset() and env.step(action).
It never sees T, R, or the grid: everything it knows comes from (s, a, r, s', done) samples.

Terminal vs. step cap
---------------------
env.step() returns done=True both on a real terminal and when the env hits its own step cap
(documented default 200), and the interface does not say which. So the agent ends episodes
itself at `step_cap` (default 199). Invariant: agent cap < env cap. Then every `done` from
env.step() is a real terminal (max term = 0); when the agent's cap stops an episode, the last
update was made with done=False and bootstraps from Q(s', .), and rollout/evaluate report "cap".
A real terminal reached on the agent's final step is still updated correctly: done=True is
passed, and terminal states never get a Q row (the agent never acts from them) anyway.
"""
import numpy as np


class QLearningAgent:
    def __init__(self, actions=("N", "E", "S", "W"), alpha=0.5, gamma=0.9, epsilon=0.8,
                 alpha_min=0.05, epsilon_min=0.05, decay=0.995, seed=0):
        self.actions = tuple(actions)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.alpha_min, self.epsilon_min, self.decay = alpha_min, epsilon_min, decay
        self.rng = np.random.default_rng(seed)  # single seeded RNG -> reproducible runs
        self.q = {}  # {state: {action: value}}, only for states the agent has acted from

    def _row(self, s):
        """Q-values for s, created at 0 on first visit."""
        return self.q.setdefault(s, {a: 0.0 for a in self.actions})

    def best_action(self, s):
        """Deterministic greedy action (ties -> first in self.actions; unseen -> actions[0])."""
        row = self.q.get(s)
        return max(self.actions, key=row.get) if row else self.actions[0]

    def choose_action(self, s):
        """Epsilon-greedy: random action w.p. epsilon, else argmax Q (random tie-break)."""
        if self.rng.random() < self.epsilon:
            return self.actions[self.rng.integers(len(self.actions))]
        row = self._row(s)
        best = max(row.values())
        ties = [a for a in self.actions if row[a] == best]
        return ties[self.rng.integers(len(ties))]

    def update(self, s, a, r, s_next, done):
        """Q(s,a) <- (1-alpha) Q(s,a) + alpha [r + gamma max_a' Q(s',a')].

        `done` means s_next is a true terminal (max term = 0), not a step-cap truncation.
        """
        nxt = self.q.get(s_next)
        future = 0.0 if done or not nxt else max(nxt.values())
        row = self._row(s)
        row[a] = (1 - self.alpha) * row[a] + self.alpha * (r + self.gamma * future)

    def end_episode(self):
        """Decay alpha and epsilon, floored at their minimums."""
        self.alpha = max(self.alpha_min, self.alpha * self.decay)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decay)

    def greedy_policy(self):
        """{state: argmax_a Q(s, a)} for every state the agent has acted from."""
        return {s: self.best_action(s) for s in self.q}


def _print_log(path, title):
    """Path log: step, state, action, next_state, reward (+ cumulative reward)."""
    print(title)
    print("step, state, action, next_state, reward, cumulative")
    total = 0.0
    for t, s, a, s2, r in path:
        total += r
        print(f"{t}, {s}, {a}, {s2}, {r:+.2f}, {total:+.2f}")


def train(env, agent, episodes=2000, log_episodes=(0,), step_cap=199):
    """Run Q-learning episodes; return per-episode total reward. Requires step_cap < env's cap."""
    rewards = []
    for ep in range(episodes):
        s, total, path = env.reset(), 0.0, []
        for t in range(1, step_cap + 1):
            a = agent.choose_action(s)
            s2, r, done = env.step(a)
            agent.update(s, a, r, s2, done)  # agent cap < env cap -> done is a real terminal
            path.append((t, s, a, s2, r))
            total += r
            s = s2
            if done:
                break
        eps = agent.epsilon  # epsilon this episode ran at, before decay
        agent.end_episode()
        rewards.append(total)
        if ep in log_episodes:
            _print_log(path, f"--- training episode {ep} (epsilon={eps:.3f}) ---")
    return rewards


def rollout(env, agent, step_cap=199):
    """One greedy episode; returns (path, ended) with path rows (step, s, a, s', r).

    ended=True means a real terminal (requires step_cap < env's cap); False means the agent's cap.
    """
    s, path = env.reset(), []
    for t in range(1, step_cap + 1):
        a = agent.best_action(s)
        s2, r, done = env.step(a)
        path.append((t, s, a, s2, r))
        s = s2
        if done:
            return path, True  # agent cap < env cap -> real terminal
    return path, False


def evaluate(env, agent, episodes=100, step_cap=199, log=True):
    """Greedy runs: success/failure by the final reward sign, cap if the agent's cap is hit.

    Requires step_cap < env's cap so a capped episode is never mistaken for a terminal.

    With log=True, prints the path log of the first evaluation episode.
    """
    out = {"success": 0, "failure": 0, "cap": 0}
    steps = []
    for ep in range(episodes):
        path, ended = rollout(env, agent, step_cap)
        steps.append(len(path))
        if not ended:
            out["cap"] += 1
        else:
            out["success" if path[-1][4] > 0 else "failure"] += 1
        if log and ep == 0:
            _print_log(path, "--- greedy evaluation episode 0 ---")
    out["mean_steps"] = float(np.mean(steps)) if steps else 0.0
    return out
