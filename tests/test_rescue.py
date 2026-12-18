import numpy as np
import pytest

from baselines import greedy, oracle
from environment import Rescue
from graph_generator import Scenario, generate


def test_reset():
    env = Rescue()
    for seed in range(20):
        case = generate(seed)
        obs = env.reset(seed)
        assert env.case == case and env.accessibility() < 1
        assert env.action_mask().sum() == 6
        while not env.done:
            old = env.accessibility()
            action = np.flatnonzero(env.action_mask())[0]
            _, reward, done = env.step(action)
            assert old <= reward <= 1
            assert not env.action_mask()[action]
            with pytest.raises(ValueError):
                env.step(action)
        assert done and env.remaining == 0 and not env.action_mask().any()
        with pytest.raises(ValueError):
            env.step(min(env.closed))
        for a, b in zip(obs, env.reset(seed)):
            np.testing.assert_array_equal(a, b)


def test_planning():
    env = Rescue(Scenario((0, 1, 100, 10), ((0, 1), (0, 3), (1, 2)), (0, 1, 2), 2))
    assert env.accessibility() == 0
    assert oracle(env) == ((0, 2), 102 / 111)
    assert greedy(env) == 1
    assert sum(env.step(greedy(env))[1] for _ in range(2)) == pytest.approx(21 / 111)


def test_last_road():
    env = Rescue(Scenario((0, 10), ((0, 1),), (0,)))
    assert env.step(0)[1:] == (1, True)
