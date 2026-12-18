import numpy as np
import torch
from torch import nn


class GraphQ(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.encode = nn.Linear(3, hidden)
        self.layers = nn.ModuleList(nn.Linear(hidden * 3, hidden) for _ in range(2))
        self.head = nn.Sequential(nn.Linear(hidden * 3 + 2, hidden),
                                  nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, states):
        device = self.encode.weight.device
        x, edges, closed, budget = [
            torch.as_tensor(np.stack(values), device=device) for values in zip(*states)
        ]
        h = self.encode(x).relu()
        batch = torch.arange(len(states), device=device)[:, None]
        u, v = edges.long().unbind(-1)
        adj = h.new_zeros(len(states), 2, h.size(1), h.size(1))
        adj[batch, closed.long(), u, v] = 1
        adj[batch, closed.long(), v, u] = 1
        for layer in self.layers:
            opened, blocked = (adj @ h[:, None]).unbind(1)
            h = layer(torch.cat((h, opened, blocked), -1)).relu()
        a, b = h[batch, u], h[batch, v]
        pool = h.mean(1, keepdim=True).expand_as(a)
        features = torch.cat((a + b, (a - b).abs(), pool, closed.unsqueeze(-1),
                              budget.float()[:, None, None].expand_as(a[..., :1])), -1)
        return self.head(features).squeeze(-1).masked_fill(~closed, -torch.inf)

    @torch.no_grad()
    def act(self, state):
        return self([state]).argmax().item()


def load_model(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = GraphQ(data["hidden"])
    model.load_state_dict(data["weights"])
    return model.eval()
