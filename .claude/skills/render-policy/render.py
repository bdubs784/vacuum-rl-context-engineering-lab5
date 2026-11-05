"""Text visuals for the /render-policy skill: policy arrows and per-action Q-values.

Import from a notebook:
    sys.path.append("../.claude/skills/render-policy"); from render import policy_grid, q_grid
Or run a quick baseline demo:
    python .claude/skills/render-policy/render.py --living-cost -0.04 --episodes 2000 --seed 0
"""
import argparse
import sys
from pathlib import Path

ARROWS = {"N": "^", "E": ">", "S": "v", "W": "<"}
OBSTACLE = (1, 2)
SIZE = 4
CELL = 17  # character width of one Q-value cell


def policy_grid(policy):
    """Arrow grid, top row y=3. X = obstacle, . = no learned action (terminal or unvisited)."""
    rows = []
    for y in reversed(range(SIZE)):
        cells = ["X" if (x, y) == OBSTACLE else ARROWS.get(policy.get((x, y)), ".") for x in range(SIZE)]
        rows.append(" ".join(cells))
    return "\n".join(rows)


def q_grid(q):
    """Each cell shows Q for N (top), W and E (middle), S (bottom), like the lecture gridworld."""
    lines = []
    for y in reversed(range(SIZE)):
        top, mid, bot = [], [], []
        for x in range(SIZE):
            qs = q.get((x, y))
            if (x, y) == OBSTACLE or not qs:
                top.append("")
                mid.append("X" if (x, y) == OBSTACLE else ".")
                bot.append("")
            else:
                top.append(f"{qs.get('N', 0.0):.2f}")
                mid.append(f"{qs.get('W', 0.0):.2f}   {qs.get('E', 0.0):.2f}")
                bot.append(f"{qs.get('S', 0.0):.2f}")
        for part in (top, mid, bot):
            lines.append("|".join(cell.center(CELL) for cell in part))
        lines.append("-" * (CELL * SIZE + SIZE - 1))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Train a baseline agent and render what it learned.")
    parser.add_argument("--living-cost", type=float, default=-0.04)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from q_agent import QLearningAgent, evaluate, train
    from vacuum_env import VacuumEnv, value_iteration

    env = VacuumEnv(living_cost=args.living_cost, step_cap=200, seed=args.seed)
    agent = QLearningAgent(gamma=args.gamma, seed=args.seed)
    train(env, agent, args.episodes, log_episodes=())

    print("Greedy evaluation path log:")
    evaluate(env, agent, episodes=1, step_cap=199, log=True)
    print("\nLearned policy:\n" + policy_grid(agent.greedy_policy()))
    print("\nValue-iteration policy:\n" + policy_grid(value_iteration(args.living_cost, args.gamma)))
    print("\nQ-values:\n" + q_grid(agent.q))


if __name__ == "__main__":
    main()
