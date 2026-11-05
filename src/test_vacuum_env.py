import os
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vacuum_env import (  # noqa: E402
    _STATES, _TERMINAL_REWARDS, ACTIONS, VacuumEnv, _q, _values, value_iteration,
)


def run_from(env, state, action):
    env.reset()
    env._state = state  # test-only: place robot
    return env.step(action)


class TestVacuumEnv(unittest.TestCase):
    def test_reset_returns_start(self):
        env = VacuumEnv(seed=0)
        self.assertEqual(env.reset(), (0, 3))
        self.assertEqual(env.actions((0, 3)), ACTIONS)

    def test_seed_reproducible(self):
        def trajectory(seed):
            env = VacuumEnv(seed=seed)
            env.reset()
            return [env.step("E") for _ in range(20) if not env._done]
        self.assertEqual(trajectory(42), trajectory(42))

    def test_wall_bump_stays(self):
        env = VacuumEnv(seed=1)
        for _ in range(200):
            # N from top-left: intended and W-slip hit walls; E-slip moves to (1, 3).
            s, r, done = run_from(env, (0, 3), "N")
            self.assertIn(s, {(0, 3), (1, 3)})
            self.assertFalse(done)

    def test_obstacle_cannot_be_entered(self):
        env = VacuumEnv(seed=2)
        for start, action in [((0, 2), "E"), ((1, 3), "S"), ((2, 2), "W"), ((1, 1), "N")]:
            for _ in range(300):
                s, _, _ = run_from(env, start, action)
                self.assertNotEqual(s, (1, 2))

    def test_terminals_end_episode(self):
        env = VacuumEnv(seed=3)
        seen = {}
        for start, action, terminal in [((1, 1), "S", (1, 0)), ((3, 1), "S", (3, 0))]:
            for _ in range(200):
                s, r, done = run_from(env, start, action)
                if s == terminal:
                    self.assertTrue(done)
                    seen[terminal] = r
                    with self.assertRaises(RuntimeError):
                        env.step("N")
                    break
        self.assertEqual(set(seen), {(1, 0), (3, 0)})
        self.assertEqual(seen[(1, 0)], -1.0)
        self.assertEqual(seen[(3, 0)], 10.0)

    def test_living_cost_on_nonterminal(self):
        env = VacuumEnv(living_cost=-0.5, seed=4)
        _, r, done = run_from(env, (2, 2), "N")
        self.assertEqual(r, -0.5)
        self.assertFalse(done)

    def test_slip_frequencies(self):
        env = VacuumEnv(seed=5)
        n = 20_000
        counts = Counter(run_from(env, (2, 2), "N")[0] for _ in range(n))
        self.assertAlmostEqual(counts[(2, 3)] / n, 0.8, delta=0.015)  # intended N
        self.assertAlmostEqual(counts[(3, 2)] / n, 0.1, delta=0.01)   # slip E
        self.assertAlmostEqual(counts[(1, 2)] / n, 0.0)               # obstacle W -> stays
        self.assertAlmostEqual(counts[(2, 2)] / n, 0.1, delta=0.01)   # slip W blocked
        self.assertEqual(counts[(2, 1)], 0)                           # never backwards

    def test_slip_frequencies_all_actions(self):
        # From (2, 1) all four neighbours are open, so every outcome is a distinct cell.
        env = VacuumEnv(seed=8)
        n = 20_000
        nbr = {"N": (2, 2), "E": (3, 1), "S": (2, 0), "W": (1, 1)}
        perp = {"N": "EW", "S": "EW", "E": "NS", "W": "NS"}
        back = {"N": "S", "S": "N", "E": "W", "W": "E"}
        for a in ACTIONS:
            counts = Counter(run_from(env, (2, 1), a)[0] for _ in range(n))
            self.assertAlmostEqual(counts[nbr[a]] / n, 0.8, delta=0.015, msg=a)
            for p in perp[a]:
                self.assertAlmostEqual(counts[nbr[p]] / n, 0.1, delta=0.01, msg=a + p)
            self.assertEqual(counts[nbr[back[a]]], 0, msg=a)
            self.assertEqual(counts[(2, 1)], 0, msg=a)

    def test_step_cap(self):
        env = VacuumEnv(step_cap=5, seed=6)
        env.reset()
        steps, done = 0, False
        while not done:
            _, _, done = env.step("W")  # hugs left wall, cannot reach a terminal quickly
            steps += 1
        self.assertEqual(steps, 5)
        env = VacuumEnv(step_cap=3, seed=7)
        env.reset()
        results = [env.step("N") for _ in range(3)]
        self.assertEqual([d for _, _, d in results], [False, False, True])

    def test_value_iteration_policy(self):
        policy = value_iteration(-0.04, 0.9)
        expected_grid = [  # top row (y=3) first; X = obstacle, T = terminal
            "E E S S",
            "S X S S",
            "E E E S",
            "N T E T",
        ]
        expected = {
            (x, 3 - row): a
            for row, line in enumerate(expected_grid)
            for x, a in enumerate(line.split())
            if a not in ("X", "T")
        }
        self.assertEqual(len(expected), 13)
        self.assertEqual(policy, expected)

    def test_value_iteration_bellman_residual(self):
        V = _values(-0.04, 0.9)
        for s in _STATES:
            if s in _TERMINAL_REWARDS:
                self.assertEqual(V[s], 0.0)
                continue
            backup = max(_q(V, s, a, -0.04, 0.9) for a in ACTIONS)
            self.assertAlmostEqual(backup, V[s], delta=1e-8, msg=str(s))

if __name__ == "__main__":
    unittest.main(verbosity=2)
