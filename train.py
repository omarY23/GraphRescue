import argparse
import random
from collections import deque
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from environment import Rescue
from graph_generator import FAMILIES, freeze, generate, results_dir
from models.gnn_dqn import GraphQ


def update(net, target, optimizer, batch, gamma):
    states, actions, rewards, after, done = zip(*batch)
    q = net(states)
    def tensor(values):
        return torch.as_tensor(values, device=q.device)

    prediction = q.gather(1, tensor(actions)[:, None]).flatten()
    with torch.no_grad():
        future = target(after).amax(1).masked_fill(tensor(done), 0)
        expected = tensor(rewards) + gamma * future
    loss = torch.nn.functional.smooth_l1_loss(prediction, expected)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def validate(net, family):
    score = 0
    for i in range(20):
        env = Rescue(generate(2_000_000_000 + i, family=family))
        while not env.done:
            score += env.step(net.act(env.observe()))[1]
    return score / 20


def train(cfg):
    freeze(family=cfg.family)
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    out = Path(cfg.out) if cfg.out else results_dir(cfg.family)
    out.mkdir(parents=True, exist_ok=True)
    net = GraphQ(cfg.hidden).to(cfg.device)
    target = deepcopy(net).eval()
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    memory = deque(maxlen=cfg.capacity)
    history = []
    updates = 0
    env = Rescue()
    for episode in range(cfg.episodes):
        state = env.reset(scenario=generate(3_000_000_000 + episode, family=cfg.family))
        eps = max(cfg.end, cfg.start - (cfg.start - cfg.end) * episode /
                  max(1, int(cfg.episodes * 0.8)))
        score = 0
        while not env.done:
            action = rng.choice(sorted(env.closed)) if rng.random() < eps else net.act(state)
            after, reward, done = env.step(action)
            memory.append((state, action, reward, after, done))
            state = after
            score += reward
            if len(memory) >= cfg.batch:
                update(net, target, optimizer, rng.sample(memory, cfg.batch), cfg.gamma)
                updates += 1
                if updates % cfg.sync == 0:
                    target.load_state_dict(net.state_dict())
        history.append(score)
    if not updates:
        raise ValueError("Increase episodes or decrease batch size to train")
    val = validate(net, cfg.family)
    torch.save(dict(weights=net.state_dict(), hidden=cfg.hidden, config=vars(cfg),
                    validation=val), out / "model.pt")
    curve = pd.Series(history, name="return")
    curve.to_csv(out / "learning.csv")
    curve.rolling(50, min_periods=1).mean().plot(xlabel="Episode", ylabel="Return (50 episode mean)")
    plt.tight_layout()
    plt.savefig(out / "learning.png")
    print(cfg.seed, cfg.device, updates, "updates, validation return", val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=FAMILIES, default="standard")
    for key, default in dict(seed=42, episodes=1000, hidden=64, lr=0.001, batch=32,
                             capacity=10000, start=1.0, end=0.05, sync=200, gamma=1.0,
                             device="cuda" if torch.cuda.is_available() else "cpu",
                             out="").items():
        parser.add_argument("--" + key, type=type(default), default=default)
    train(parser.parse_args())
