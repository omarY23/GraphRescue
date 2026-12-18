from numbers import Integral

import networkx as nx
import numpy as np

from graph_generator import generate


class Rescue:
    def __init__(self, scenario=None):
        self.reset(scenario=scenario)

    def reset(self, seed=0, scenario=None):
        self.case = c = scenario or generate(seed)
        self.remaining = c.budget
        self.closed = set(c.closed)
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(len(c.population)))
        self.graph.add_edges_from(e for i, e in enumerate(c.edges) if i not in self.closed)
        self.total = sum(c.population)
        return self.observe()

    @property
    def done(self):
        return not self.remaining or not self.closed

    def action_mask(self):
        mask = np.zeros(len(self.case.edges), dtype=bool)
        if not self.done:
            mask[list(self.closed)] = True
        return mask

    def served(self, repairs=()):
        graph = self.graph.copy() if repairs else self.graph
        graph.add_edges_from(self.case.edges[i] for i in repairs)
        return sum(self.case.population[i] for i in nx.node_connected_component(graph, 0))

    def accessibility(self):
        return self.served() / self.total

    def observe(self):
        reached = nx.node_connected_component(self.graph, 0)
        nodes = [(p / 100, i == 0, i in reached)
                 for i, p in enumerate(self.case.population)]
        return (np.asarray(nodes, np.float32), np.asarray(self.case.edges),
                np.array([i in self.closed for i in range(len(self.case.edges))]),
                self.remaining / self.case.budget)

    def step(self, action):
        if (self.done or not isinstance(action, Integral)
                or isinstance(action, bool) or action not in self.closed):
            raise ValueError("Illegal repair")
        self.closed.remove(action)
        self.graph.add_edge(*self.case.edges[action])
        self.remaining -= 1
        return self.observe(), self.accessibility(), self.done
