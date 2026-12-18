import networkx as nx
import pytest

from baselines import choose, greedy, oracle
from environment import Rescue
from graph_generator import freeze, generate


def test_corridor_structure():
    for seed in range(25):
        case = generate(seed, family="corridors")
        assert case == generate(seed, family="corridors")
        assert len(case.closed) == 6 and case.budget == 3
        assert nx.is_connected(nx.Graph(case.edges))
        env = Rescue(case)
        assert sorted(map(len, nx.connected_components(env.graph))) == [1, 1, 1, 1, 2, 3, 3]
        assert env.served((greedy(env),)) - env.served() >= 25
        assert max(env.served((i,)) for i in env.closed) <= env.served() + 70


def test_separate_benchmarks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original = freeze()
    hard = freeze(family="corridors")
    assert original != hard and original == freeze()
    assert hard == freeze(family="corridors")
    with pytest.raises(ValueError):
        generate(0, n=15, family="corridors")


def test_two_step_planner():
    env = Rescue(generate(0, family="corridors"))
    first = choose("lookahead", env, None)
    assert first in env.closed and env.remaining == 3
    env.step(first)
    assert choose("lookahead", env, None) == oracle(env)[0][0]
    env.step(choose("lookahead", env, None))
    assert choose("lookahead", env, None) == greedy(env)
