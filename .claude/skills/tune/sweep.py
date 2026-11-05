"""Hyperparameter sweep for the /tune skill.

Varies ONE parameter over the given values (everything else at the baseline), trains with
several seeds, and prints a markdown table. Uses only the public interfaces of
src/vacuum_env.py and src/q_agent.py.

Usage:
    python .claude/skills/tune/sweep.py --param alpha --values 0.1 0.3 0.5
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from q_agent import QLearningAgent, evaluate, train  # noqa: E402
from vacuum_env import VacuumEnv, value_iteration  # noqa: E402

BASELINE = {"living_cost": -0.04, "alpha": 0.5, "gamma": 0.9, "epsilon": 0.8}
STEP_CAP = 200


def run(cfg, episodes, seed):
    """Train one agent; return (success %, mean steps, mean return of last 100 episodes, VI match)."""
    env = VacuumEnv(living_cost=cfg["living_cost"], step_cap=STEP_CAP, seed=seed)
    agent = QLearningAgent(alpha=cfg["alpha"], gamma=cfg["gamma"], epsilon=cfg["epsilon"], seed=seed)
    # Agent cap must be below the env cap so env `done` always means a real terminal.
    returns = train(env, agent, episodes, log_episodes=(), step_cap=STEP_CAP - 1)
    stats = evaluate(env, agent, episodes=100, step_cap=STEP_CAP - 1, log=False)

    mdp_policy = value_iteration(cfg["living_cost"], cfg["gamma"])
    learned = agent.greedy_policy()
    match = np.mean([learned.get(s) == a for s, a in mdp_policy.items()])
    return stats["success"], stats["mean_steps"], np.mean(returns[-100:]), match


def main():
    parser = argparse.ArgumentParser(description="One-at-a-time hyperparameter sweep.")
    parser.add_argument("--param", required=True, choices=list(BASELINE))
    parser.add_argument("--values", required=True, nargs="+", type=float)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    print(f"Sweep: {args.param} | baseline {BASELINE} | {args.episodes} episodes | seeds {args.seeds}\n")
    print(f"| {args.param} | success % | mean steps | return (last 100) | matches VI % |")
    print("|---|---|---|---|---|")
    for value in args.values:
        cfg = {**BASELINE, args.param: value}
        results = np.array([run(cfg, args.episodes, seed) for seed in args.seeds])
        mean, std = results.mean(axis=0), results.std(axis=0)
        print(f"| {value:g} | {mean[0]:.0f} ± {std[0]:.0f} | {mean[1]:.1f} | {mean[2]:.2f} | {100 * mean[3]:.0f} |")


if __name__ == "__main__":
    main()
