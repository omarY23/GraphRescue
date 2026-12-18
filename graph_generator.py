import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import networkx as nx


@dataclass(frozen=True)
class Scenario:
    population: tuple[int, ...]  # hospital is always node 0
    edges: tuple[tuple[int, int], ...]
    closed: tuple[int, ...]
    budget: int = 3


FAMILIES = ("standard", "corridors")


def results_dir(family):
    if family not in FAMILIES:
        raise ValueError(family)
    return Path("results") if family == "standard" else Path("results") / family


def corridors(seed):
    """Two disconnected districts behind small settlements, plus two direct repairs."""
    rng = random.Random(seed)
    home = [0, 1, 2]
    open_roads = [(0, 1), (0, 2), (1, 2)]
    blocked = [(rng.choice(home), i) for i in (3, 4, 5, 6)]
    blocked.extend([(3, 7), (4, 8)])
    districts = [[7, 9], [8, 10]]
    rng.choice(districts).append(11)
    for group in districts:
        open_roads.extend((group[0], i) for i in group[1:])
    pop = [0] + [rng.randint(5, 25) for _ in range(2)]
    pop += [rng.randint(1, 12) for _ in range(2)]
    pop += [rng.randint(25, 70) for _ in range(2)]
    pop += [rng.randint(45, 100) for _ in range(5)]
    # Randomize IDs so a policy cannot identify the districts by position.
    ids = [0] + rng.sample(range(1, 12), 11)
    weights = [0] * 12
    for i, node in enumerate(ids):
        weights[node] = pop[i]
    def edge(pair):
        return tuple(sorted(ids[i] for i in pair))
    edges = tuple(sorted(map(edge, open_roads + blocked)))
    closed = tuple(sorted(edges.index(edge(pair)) for pair in blocked))
    return Scenario(tuple(weights), edges, closed)


def generate(seed, n=12, closures=6, budget=3, *, family="standard"):
    if family == "corridors":
        if (n, closures, budget) != (12, 6, 3):
            raise ValueError("Corridors requires 12 nodes, 6 closures and 3 repairs")
        return corridors(seed)
    if family != "standard":
        raise ValueError(family)
    if not (10 <= n <= 20 and 1 <= closures <= n + 2 and budget > 0):
        raise ValueError("Check node count, closures and budget")
    rng = random.Random(seed)
    pop = (0,) + tuple(rng.randint(1, 100) for _ in range(n - 1))
    while True:
        graph = nx.random_labeled_tree(n, seed=rng)
        graph.add_edges_from(rng.sample(sorted(nx.non_edges(graph)), 3))
        edges = tuple(sorted(tuple(sorted(e)) for e in graph.edges))
        closed = tuple(sorted(rng.sample(range(len(edges)), closures)))
        graph.remove_edges_from(edges[i] for i in closed)
        if not nx.is_connected(graph):
            return Scenario(pop, edges, closed, budget)


def freeze(seed=2026, count=100, family="standard"):
    if not 0 <= seed < 10**9 or count < 1:
        raise ValueError("Invalid benchmark seed or count")
    root = results_dir(family)
    path = root / f"test_{seed}_{max(count, 100)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        cases = [asdict(generate(seed + i, family=family)) for i in range(max(count, 100))]
        path.write_text(json.dumps(cases))
    return [Scenario(tuple(c["population"]), tuple(map(tuple, c["edges"])),
                     tuple(c["closed"]), c["budget"])
            for c in json.loads(path.read_text())[:count]]
