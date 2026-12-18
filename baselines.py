from functools import lru_cache
from itertools import permutations


def greedy(env):
    return max(sorted(env.closed), key=lambda i: env.served((i,)))


def oracle(env, horizon=None):
    @lru_cache(None)
    def score(subset):
        return env.served(subset)

    def value(plan):
        return sum(score(frozenset(plan[:k])) for k in range(1, len(plan) + 1))

    length = min(env.remaining, len(env.closed))
    if horizon is not None:
        length = min(length, horizon)
    best = max(permutations(sorted(env.closed), length), key=value)
    return best, value(best) / env.total


def choose(method, env, rng, model=None):
    if method == "random":
        return rng.choice(sorted(env.closed))
    if method == "greedy":
        return greedy(env)
    if method == "lookahead":
        return oracle(env, horizon=2)[0][0]
    if method == "oracle":
        return oracle(env)[0][0]
    if method == "RL" and model is not None:
        return model.act(env.observe())
    raise ValueError(method)
