"""Unit tests for src/q_agent.py. Run: python -m unittest src/test_q_agent.py"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from q_agent import QLearningAgent, evaluate, rollout, train  # noqa: E402
from vacuum_env import VacuumEnv  # noqa: E402

START = (0, 3)


class TestUpdateRule(unittest.TestCase):
    def test_hand_computed_updates(self):
        ag = QLearningAgent(alpha=0.5, gamma=0.9)
        ag.q[(1, 1)] = {"N": 1.0, "E": 2.0, "S": 0.0, "W": -1.0}
        # Non-terminal: 0.5*0 + 0.5*(-0.04 + 0.9*2.0) = 0.88
        ag.update((0, 0), "E", -0.04, (1, 1), False)
        self.assertAlmostEqual(ag.q[(0, 0)]["E"], 0.88)
        # Same pair again: 0.5*0.88 + 0.5*(0 + 0.9*2.0) = 1.34
        ag.update((0, 0), "E", 0.0, (1, 1), False)
        self.assertAlmostEqual(ag.q[(0, 0)]["E"], 1.34)
        # Terminal: max term ignored even though Q(s') exists -> 0.5*1.0 = 0.5
        ag.update((0, 0), "N", 1.0, (1, 1), True)
        self.assertAlmostEqual(ag.q[(0, 0)]["N"], 0.5)
        # Unseen next state bootstraps from 0 and is not added to q
        ag.update((0, 0), "S", -1.0, (9, 9), False)
        self.assertAlmostEqual(ag.q[(0, 0)]["S"], -0.5)
        self.assertNotIn((9, 9), ag.q)

    def test_decay_floors(self):
        ag = QLearningAgent(decay=0.5)
        for _ in range(20):
            ag.end_episode()
        self.assertEqual((ag.alpha, ag.epsilon), (0.05, 0.05))

    @staticmethod
    def _fake_run(done_at, step_cap):
        """Train one episode on a fake env that returns done at t=done_at; return update flags."""
        class FakeEnv:
            def reset(self):
                self.t = 0
                return 0

            def step(self, a):
                self.t += 1
                return 0, 1.0, self.t >= done_at

        calls = []

        class Spy(QLearningAgent):
            def update(self, s, a, r, s2, done):
                calls.append(done)
                super().update(s, a, r, s2, done)

        train(FakeEnv(), Spy(), episodes=1, log_episodes=(), step_cap=step_cap)
        return calls

    def test_step_cap_is_truncation_not_terminal(self):
        # Env would stop at t=4 (its cap); agent cap 3 < 4 ends first -> all bootstrap.
        self.assertEqual(self._fake_run(done_at=4, step_cap=3), [False, False, False])

    def test_done_before_cap_is_terminal(self):
        # Env returns done at t=2, agent cap 3 -> that done is a real terminal.
        self.assertEqual(self._fake_run(done_at=2, step_cap=3), [False, True])


class TestTraining(unittest.TestCase):
    def test_seed_reproducibility(self):
        runs = []
        for _ in range(2):
            ag = QLearningAgent(seed=0)
            runs.append((train(VacuumEnv(seed=0), ag, 300, log_episodes=()), ag.q))
        self.assertEqual(runs[0], runs[1])

    def test_greedy_path_reaches_recharge(self):
        ag = QLearningAgent(seed=0)
        train(VacuumEnv(seed=0), ag, 2000, log_episodes=())
        path, ended = rollout(VacuumEnv(seed=1), ag)
        self.assertEqual(path[0][1], START)
        self.assertTrue(ended)               # stopped before the cap ...
        self.assertGreater(path[-1][4], 0)   # ... on the positive (recharge) terminal
        stats = evaluate(VacuumEnv(seed=2), ag, episodes=200)
        self.assertGreaterEqual(stats["success"], 160, stats)


if __name__ == "__main__":
    unittest.main()
