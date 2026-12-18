import argparse
import random
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
import torch

from baselines import choose
from environment import Rescue
from graph_generator import FAMILIES, freeze, results_dir
from models.gnn_dqn import load_model


def evaluate(seed, scenarios, out, family="standard"):
    out = out or results_dir(family)
    torch.set_num_threads(1)
    model = load_model(out / "model.pt")
    rows = []
    for i, case in enumerate(freeze(seed, scenarios, family)):
        rng = random.Random(seed + i)
        for method in ("oracle", "random", "greedy", "lookahead", "RL"):
            env = Rescue(case)
            access = [env.accessibility()]
            actions = []
            elapsed = 0
            while not env.done:
                start = perf_counter()
                action = choose(method, env, rng, model)
                elapsed += perf_counter() - start
                actions.append(action)
                access.append(env.step(action)[1])
            score = sum(access[1:])
            if method == "oracle":
                optimal = score
            assert score <= optimal + 1e-10
            rows.append(dict(seed=seed+i, method=method, reward=score,
                             final_pct=100*access[-1], gap=abs(optimal-score),
                             decision_ms=elapsed*1000, repairs=actions,
                             **{f"step{k}": a for k, a in enumerate(access)}))
    df = pd.DataFrame(rows)
    df.to_csv(out / "cases.csv", index=False)
    means = df.groupby("method").mean(numeric_only=True)
    table = means[["reward", "final_pct", "gap", "decision_ms"]]
    table.to_csv(out / "summary.csv")
    print(table)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    means.filter(regex="^step").T.plot(ax=axes[0], marker="o", ylabel="Mean accessibility")
    means.gap.plot.bar(ax=axes[1], rot=0, ylabel="Mean oracle gap")
    fig.tight_layout()
    fig.savefig(out / "benchmark.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--scenarios", type=int, default=100)
    parser.add_argument("--family", choices=FAMILIES, default="standard")
    parser.add_argument("--out", type=Path)
    evaluate(**vars(parser.parse_args()))
