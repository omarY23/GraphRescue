import random

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from baselines import choose
from environment import Rescue
from graph_generator import FAMILIES, generate, results_dir
from models.gnn_dqn import load_model

st.set_page_config(page_title="GraphRescue", layout="wide")
st.title("GraphRescue")
st.caption("Synthetic storm recovery • One crew, three repairs • Node labels show ID and population")
family = st.sidebar.selectbox("Scenario family", FAMILIES)
if family == "corridors":
    st.caption("Two districts need two repairs each. Two smaller communities need only one.")
root = results_dir(family)
checkpoint = root / "model.pt"
methods = ["greedy", "random", "lookahead", "oracle"]
if checkpoint.exists():
    methods.append("RL")
else:
    st.info(f"RL disabled until you train {checkpoint}.")
seed = st.sidebar.number_input("Scenario seed", 0, 999999999, 2026)
method = st.sidebar.selectbox("Policy", methods)
reset = st.sidebar.button("Reset")
if reset or st.session_state.get("key_case") != (family, seed, method):
    st.session_state.key_case = (family, seed, method)
    st.session_state.steps = 0

case = generate(seed, family=family)
env = Rescue(case)
rng = random.Random(seed)
model = load_model(checkpoint) if method == "RL" else None
def advance():
    st.session_state.steps += 1


st.sidebar.button("Repair next road", on_click=advance,
                  disabled=st.session_state.steps >= case.budget)
history = []
score = 0
for k in range(st.session_state.steps):
    action = choose(method, env, rng, model)
    u, v = case.edges[action]
    score += env.step(action)[1]
    history.append(f"{k+1}. Road #{action} • {u} ↔ {v} • {env.accessibility():.1%} served")
if st.session_state.steps == case.budget:
    st.sidebar.success("Repair budget spent")
a, b, c = st.columns(3)
a.metric("Repairs left", env.remaining)
b.metric("Population served", f"{env.served()} / {env.total}")
c.metric("Cumulative reward", f"{score:.3f}")
left, right = st.columns([3, 2])
graph = nx.Graph()
graph.add_nodes_from(env.graph)
graph.add_edges_from(case.edges)
pos = nx.spring_layout(graph, seed=seed, iterations=120)
fig, ax = plt.subplots(figsize=(8, 6))
reachable = nx.node_connected_component(env.graph, 0)
for closed, color, style in [(True, "#ce3947", "dashed"), (False, "#138458", "solid")]:
    roads = [e for i, e in enumerate(case.edges) if (i in env.closed) == closed]
    nx.draw_networkx_edges(graph, pos, roads, edge_color=color, style=style, width=2, ax=ax)
nx.draw_networkx_nodes(graph, pos, node_size=1150, ax=ax,
                       node_color=["#ffbc47" if i == 0 else "#93e6c6" if i in reachable
                                   else "#dce1ed" for i in graph])
nx.draw_networkx_labels(graph, pos, {i: f"{i}\n{p}" if i else "H"
                                     for i, p in enumerate(case.population)}, ax=ax)
ax.margins(0.13)
ax.axis("off")
left.pyplot(fig)
plt.close(fig)
left.caption("H = hospital · Mint = reachable · Gray = disconnected · Dashed red = closed")
right.subheader("Repair history")
right.write("\n\n".join(history) or "Choose Repair next road to start.")
summary = root / "summary.csv"
if summary.exists():
    right.subheader("Held-out benchmark")
    right.dataframe(pd.read_csv(summary).set_index("method").round(3))
