# GraphRescue

A synthetic road repair experiment for one crew. Each repair earns the fraction of community population connected to hospital 0 after that repair. The objective sums three rewards with discount 1. Restoring access early earns more.

## Run

Use Python 3.10 in a virtual environment. The demo runs with classical planners after installation. Run training and evaluation below to enable RL and display benchmark tables. Generated checkpoints, scenarios and plots stay local.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

On the original Windows workspace, the extra packages were installed locally. To reuse them in PowerShell, run `$env:PYTHONPATH=".deps"` first. The local run used PyTorch 2.1.0+cpu. The tests cover transitions, the planning example, symmetric edge scoring and masks. Streamlit AppTest exercised RL through all three repairs and reset.

## Reproduce

Run from the project root. Each output directory holds one run and repeating a command overwrites that run. Use the same directory for training and evaluation.

```sh
python train.py --episodes 15 --out results/smoke
python train.py --seed 42 --episodes 1000
python evaluate.py --seed 2026 --scenarios 100
python train.py --seed 43 --out results/43
python evaluate.py --out results/43
python train.py --seed 44 --out results/44
python evaluate.py --out results/44
```

The smoke run completed 14 optimizer steps and scored 1.719 on validation. Each full run uses 2,969 updates. See `python train.py --help` for settings. On a university GPU compute node with CUDA-enabled PyTorch, use a separate directory.

```sh
python train.py --device cuda --episodes 10000 --seed 42 --out results/gpu
python evaluate.py --out results/gpu
```

Training detects CUDA by default. Evaluation uses CPU for comparable timing. Tiny batches and NetworkX simulation can limit GPU speedups. Hardware and library versions can change numerical results.

## Design

1. **graph_generator.py** samples a labeled tree plus three extra roads. Default scenarios have 12 nodes, community weights 1–100, and six uniformly sampled closures. Fully accessible starts are rejected. Edge IDs follow sorted endpoint pairs.
2. **environment.py** keeps the original topology in each observation and computes hospital connectivity over open roads. One legal repair consumes one unit of budget. Terminal states have no actions.
3. **baselines.py** samples uniformly, maximizes immediate access with the lowest ID breaking ties, or searches all 120 ordered plans with cached subset scores. The toy graph yields 21/111 for greedy and 102/111 for exact planning.
4. **models/gnn_dqn.py** aggregates open and closed neighbor embeddings separately for two rounds. A shared MLP scores symmetric endpoint sums and absolute differences, mean graph embedding, closure and budget. Open roads receive negative infinity.
5. **train.py** uses Adam, Huber loss, replay and a target network synchronized every 200 updates. Exploration falls from 1 to 0.05 over 80% of training. Terminal targets contain only the reward.
6. **evaluate.py** measures decision time summed over each episode, excluding environment steps. The oracle replans each step. See cases.csv for every plan and access trajectory, summary.csv for averages, benchmark.png for access and gaps, and learning.csv and learning.png for exploratory training returns.

Training scenarios start at seed 3000000000. Validation uses 20 seeds starting at 2000000000. Each training seed changes initialization, exploration and replay sampling on the same scenario sequence. Before training, the generator freezes test seeds 2026–2125 in results/test_2026_100.json. All policies use these same graphs. The final checkpoint is evaluated without exploration. Use validation for tuning. There is no separate topology-family stress test.

## Corridor benchmark

Select **corridors** in the demo. Two direct roads serve communities of 25–70 people each. Two other roads lead to settlements of 1–12 people each. A second repair beyond either settlement connects a district of two or three communities. With three repairs, only one district can be reached. This deliberately penalizes immediate-gain greedy. The lookahead policy searches two steps, takes the first action and replans.

The demo loads training seed 42 for each family. Try corridor scenario 2121, where seed 42 fell 0.0931 short of optimal. Changing families resets the episode.

```sh
python train.py --family corridors
python evaluate.py --family corridors
python train.py --family corridors --seed 43 --out results/corridors/43
python evaluate.py --family corridors --out results/corridors/43
python train.py --family corridors --seed 44 --out results/corridors/44
python evaluate.py --family corridors --out results/corridors/44
```

Default output is results/corridors. The table averages the three summary.csv files over the same 100 frozen scenarios. Each model trained for 1,000 episodes on CPU.

| Policy | Return | Final access | Oracle gap |
|---|---:|---:|---:|
| Random | 0.6066 | 33.10% | 0.6119 |
| Greedy | 0.6783 | 26.22% | 0.5402 |
| GNN-DQN | 1.2158 | 62.41% | 0.0027 |
| Two-step lookahead | 1.2177 | 62.51% | 0.0008 |
| Oracle | 1.2185 | 62.51% | 0 |

Two-step lookahead narrowly beat the learned policy. Training and evaluation share a narrow structural pattern. The results do not establish transfer to unfamiliar road layouts. The original standard benchmark below predates the lookahead baseline.

## Standard findings

Mean over 100 held-out scenarios. Baseline timings come from the seed 42 evaluation. Times vary with machine load.

| Policy | Return | Final access | Oracle gap | CPU ms per episode |
|---|---:|---:|---:|---:|
| Random | 1.8922 | 75.99% | 0.7554 | 0.014 |
| GNN-DQN 42 | 2.6119 | 96.87% | 0.0357 | 3.109 |
| GNN-DQN 43 | 2.6287 | 98.31% | 0.0189 | 2.860 |
| GNN-DQN 44 | 2.6228 | 98.10% | 0.0249 | 2.443 |
| Greedy | 2.6464 | 98.77% | 0.0012 | 0.899 |
| Oracle | 2.6476 | 98.77% | 0 | 4.367 |

Across seeds the learned policy averaged 2.6211 return and 97.76% final access. Greedy performed better and ran faster. Its small oracle gap leaves little room for improvement on this distribution.

In scenario 2089 the seed 42 policy chose roads 8, 11 and 10. Access stayed at 49.73% throughout. Greedy and exact planning chose 2, 7 and 8, finishing at 93.05%. Try that seed in the demo.

These small synthetic graphs assume identical costs, static closures and one hospital. They omit travel times, capacity and real hazard data. The oracle scales factorially with the repair horizon. This is a research prototype for synthetic scenarios only.
