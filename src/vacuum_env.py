"""4x4 vacuum grid world simulator and value-iteration baseline.

Public interface for learners: ``reset()``, ``step(action)``, ``actions(state)``.
Transition and reward details are private (underscore-prefixed) on purpose.
"""

from __future__ import annotations

import numpy as np

State = tuple[int, int]

ACTIONS: tuple[str, ...] = ("N", "E", "S", "W")

_SIZE = 4
_START: State = (0, 3)
_OBSTACLE: State = (1, 2)
_TERMINAL_REWARDS: dict[State, float] = {(1, 0): -1.0, (3, 0): 10.0}
_DELTAS: dict[str, State] = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}
_PERPENDICULAR: dict[str, tuple[str, str]] = {
    "N": ("E", "W"), "S": ("E", "W"), "E": ("N", "S"), "W": ("N", "S"),
}
_P_INTENDED = 0.8
_P_SLIP = 0.1
_STATES: tuple[State, ...] = tuple(
    (x, y) for x in range(_SIZE) for y in range(_SIZE) if (x, y) != _OBSTACLE
)


def _move(state: State, direction: str) -> State:
    dx, dy = _DELTAS[direction]
    nxt = (state[0] + dx, state[1] + dy)
    if not (0 <= nxt[0] < _SIZE and 0 <= nxt[1] < _SIZE) or nxt == _OBSTACLE:
        return state
    return nxt


def _outcomes(state: State, action: str) -> list[tuple[float, str]]:
    a, b = _PERPENDICULAR[action]
    return [(_P_INTENDED, action), (_P_SLIP, a), (_P_SLIP, b)]


def _reward(state: State, living_cost: float) -> float:
    return _TERMINAL_REWARDS.get(state, living_cost)


class VacuumEnv:
    def __init__(self, living_cost: float = -0.04, step_cap: int = 200, seed: int | None = 0):
        self._living_cost = float(living_cost)
        self._step_cap = int(step_cap)
        self._rng = np.random.default_rng(seed)
        self._state: State = _START
        self._steps = 0
        self._done = True

    def reset(self) -> State:
        self._state = _START
        self._steps = 0
        self._done = False
        return self._state

    def actions(self, state: State) -> tuple[str, ...]:
        return ACTIONS

    def step(self, action: str) -> tuple[State, float, bool]:
        if self._done:
            raise RuntimeError("Episode is over; call reset().")
        if action not in _DELTAS:
            raise ValueError(f"Unknown action {action!r}; expected one of {ACTIONS}.")
        outcomes = _outcomes(self._state, action)
        idx = self._rng.choice(len(outcomes), p=[p for p, _ in outcomes])
        self._state = _move(self._state, outcomes[idx][1])
        self._steps += 1
        reward = _reward(self._state, self._living_cost)
        self._done = self._state in _TERMINAL_REWARDS or self._steps >= self._step_cap
        return self._state, reward, self._done


def _q(V: dict[State, float], s: State, a: str, living_cost: float, gamma: float) -> float:
    total = 0.0
    for p, d in _outcomes(s, a):
        s2 = _move(s, d)
        total += p * (_reward(s2, living_cost) + gamma * V[s2])
    return total


def _values(living_cost: float = -0.04, gamma: float = 0.9,
            tol: float = 1e-10, max_iter: int = 10_000) -> dict[State, float]:
    """Converged state values V (terminals fixed at 0). Private: used by tests."""
    V = {s: 0.0 for s in _STATES}
    non_terminal = [s for s in _STATES if s not in _TERMINAL_REWARDS]
    for _ in range(max_iter):
        delta = 0.0
        for s in non_terminal:
            v = max(_q(V, s, a, living_cost, gamma) for a in ACTIONS)
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < tol:
            break
    return V


def value_iteration(living_cost: float = -0.04, gamma: float = 0.9,
                    tol: float = 1e-10, max_iter: int = 10_000) -> dict[State, str]:
    """Optimal policy {state: action} for non-terminal states.

    Reward is received on entering s' (matching ``step``); terminal values are 0.
    """
    V = _values(living_cost, gamma, tol, max_iter)
    return {s: max(ACTIONS, key=lambda a: _q(V, s, a, living_cost, gamma))
            for s in _STATES if s not in _TERMINAL_REWARDS}
