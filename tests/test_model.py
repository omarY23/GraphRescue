import torch

from environment import Rescue
from models.gnn_dqn import GraphQ


def test_symmetric_scores_and_masks():
    env = Rescue()
    model = GraphQ()
    state = env.observe()
    nodes, edges, closed, budget = state
    scores, reversed_scores = model([state, (nodes, edges[:, ::-1], closed, budget)])
    torch.testing.assert_close(scores, reversed_scores)
    assert torch.isfinite(scores).tolist() == env.action_mask().tolist()
    action = model.act(state)
    env.step(action)
    assert closed[action] and not env.action_mask()[action]
