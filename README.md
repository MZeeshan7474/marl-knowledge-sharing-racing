# Knowledge Sharing in Multi-Agent Reinforcement Learning: A Racing Experiment

**Can a new agent learn faster by using experience that other agents have already collected?**

This repository contains a small, fully reproducible experiment that answers that question on a two-lane racing circuit. Three cars learn to drive with tabular Q-learning. Two of them are then trained twice from identical starting points: once learning alone, and once also receiving experience from the other agents.

![Side-by-side comparison of independent learning and knowledge sharing](media/preview.gif)

Full video (59 seconds): [media/side_by_side_comparison.mp4](media/side_by_side_comparison.mp4)

## The experiment

1. **Green learns the track first.** It trains for 10 laps, passes a readiness check, and then becomes a frozen reference agent.
2. **Red and blue start untrained** and complete 10 laps under two conditions:

| Condition | What red and blue learn from |
|---|---|
| Without knowledge sharing (independent learning) | Only their own driving experience |
| With knowledge sharing (cooperative learning) | Their own experience, green's earlier training experience, and each other's experience |

### What the agents share

They share transitions, the basic unit of reinforcement-learning experience:

```
state -> action -> reward -> next state
```

A receiving agent uses a shared transition to update its own Q-table, so it can learn from a situation without having to drive through it.

### How the comparison is kept fair

- Both conditions start from the same initial Q-tables and the same random seed.
- Both conditions give each learner the same number of driving decisions and the same number of learning updates.
- Shared transitions **replace** part of a learner's own replay samples. They do not add extra updates.
- Green's policy is frozen in both conditions.
- Every run writes a `fairness_audit.json` that records these checks.

The sharing condition does have access to more information. That is the point of the experiment. It does not get more learning updates.

## Results

### The run shown in the video (seed 42)

| Measure | Car | Independent | With sharing | Change |
|---|---|---:|---:|---:|
| Road-boundary mistakes, all 10 laps | Red | 204 | 174 | 15% fewer |
| | Blue | 195 | 150 | 23% fewer |
| Mean lap time during training | Red | 94.8 s | 86.8 s | 8% lower |
| | Blue | 92.9 s | 81.4 s | 12% lower |
| Final test lap, exploration off | Red | 46.7 s | 39.6 s | 15% lower |
| | Blue | 44.3 s | 36.9 s | 17% lower |

Source files: [`results/summary.csv`](results/summary.csv), [`results/fairness_audit.json`](results/fairness_audit.json).

### Five seeds (42 to 46)

The same paired experiment was repeated on five seeds, giving ten learner comparisons (red and blue on each seed). No seed was selected or removed.

| Measure | Independent (mean) | With sharing (mean) | Change | Comparisons where sharing was better |
|---|---:|---:|---:|---:|
| Road-boundary mistakes, all 10 laps | 194.2 | 148.6 | 23% fewer | 10 of 10 |
| Mean lap time during training | 92.6 s | 80.4 s | 13% lower | 10 of 10 |
| Final test lap, exploration off | 45.1 s | 40.6 s | 10% lower | 8 of 10 |

Sharing consistently made the learning phase faster and cleaner. The final learned policy was better in most comparisons but not all: on seed 45 both learners ended with more boundary mistakes on the final test lap under sharing, and two of the ten final test laps were slower. Shared experience can also mislead a learner.

Source file: [`results/multi_seed_summary.csv`](results/multi_seed_summary.csv).

![Learning curves](results/learning_curves.png)

## Run it yourself

Requirements: Python 3.11 or newer. No GPU, no paid service, and no external simulator are needed.

```bash
git clone https://github.com/MZeeshan7474/marl-knowledge-sharing-racing.git
cd marl-knowledge-sharing-racing
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS or Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Then choose one of the following.

| Goal | Command |
|---|---|
| Run the tests | `python -m unittest test_racing_lab -v` |
| Train and export the side-by-side video | `python render_comparison.py` |
| Train and export preview images only (fast) | `python render_comparison.py --preview-only` |
| Work through the full experiment step by step | `jupyter lab Racing_Knowledge_Sharing.ipynb` |

On Windows you can also double-click `START_WINDOWS.bat`, which creates the environment, installs the packages, and opens the notebook.

Each run writes a new timestamped folder under `outputs/` with videos, per-lap metrics, the communication log, plots, the fairness audit, and the final Q-tables. With the default settings (seed 42, 10 green laps, 10 comparison laps) the numbers in the first results table are reproduced exactly.

To repeat the five-seed check, set `RUN_MULTIPLE_SEEDS = True` in the notebook.

## Repository contents

| Path | Contents |
|---|---|
| `racing_lab.py` | Track, Q-learning agents, shared replay, two-lane traffic controller, rendering, and exports |
| `Racing_Knowledge_Sharing.ipynb` | The full experiment as a notebook |
| `render_comparison.py` | Command-line training and video export |
| `verify_comparison.py` | Checks an exported run against its saved telemetry |
| `test_racing_lab.py` | Unit tests: repeatability, matched budgets, causal sharing, passing, and clearance |
| `media/` | The comparison video and its preview |
| `results/` | Metrics, audit files, and plots for the published run, plus the five-seed summary |

## How it works

- **Learning rule.** Tabular Q-learning with experience replay [1]:
  `Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max Q(s',a') - Q(s,a) ]`
- **State.** Current turn class, next turn class, and lateral position (175 states).
- **Actions.** Fifteen: five steering corrections combined with three speed commands.
- **Reward.** Negative travel time, minus penalties for lateral error, road-boundary events, and waiting in traffic. Higher is better.
- **Traffic.** A deterministic reservation controller handles following and passing on the two lanes. Traffic is not part of the learned state.
- **Evaluation.** After each lap a separate test lap is driven with exploration turned off and no learning, so that policy quality can be told apart from reduced randomness.

## Limits

This is an educational experiment, and the claims should stay within what it shows.

- It is tabular Q-learning. It is not deep reinforcement learning, federated learning, or a model of real vehicle dynamics. There is no tire, inertia, or perception model.
- The state is a coarse local description of the road, so different track positions can look the same to the agent. Convergence guarantees for tabular Q-learning are not claimed here.
- Results come from one circuit and five seeds. They show that sharing helped in this setting. They do not show that it helps in general, and they say nothing about real vehicles.
- Sharing does not always help. Poorly matched shared experience can slow a learner down, as the five-seed table shows.

## How to cite

If you use this code or build on this experiment, please cite it:

```bibtex
@software{younas2026knowledgesharing,
  author  = {Younas, Muhammad Zeeshan},
  title   = {Knowledge Sharing in Multi-Agent Reinforcement Learning: A Racing Experiment},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/MZeeshan7474/marl-knowledge-sharing-racing}
}
```

GitHub also shows a "Cite this repository" button on this page, generated from `CITATION.cff`.

## License

Copyright (c) 2026 Muhammad Zeeshan Younas. Released under the [MIT License](LICENSE). You may use, modify, and redistribute this code provided the copyright notice is kept.

## Reference

[1] C. J. C. H. Watkins and P. Dayan, "Q-learning," *Machine Learning*, vol. 8, pp. 279-292, 1992.
