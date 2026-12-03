# UOWSN synthetic simulator / scenario generator

This folder exposes the same synthetic model already used in the scheduling experiments. `uowsn.py` is an unchanged copy of the model in the ACO, hybrid and matched diagnostic packages. It is the project's instance generator and scenario-based schedule evaluator. Its physical parameters are inherited experimental assumptions, not calibration against sea measurements.

## Run in VS Code

Open this `06_Simulator` folder in VS Code, select a Python kernel, then either open `UOWSN_Simulator.ipynb` or run:

```bash
python -m pip install -r requirements.txt
python run_simulator.py --instance small
python run_simulator.py --instance all
```

The command writes to `outputs/small`, `outputs/medium` or `outputs/large`. `--output my_outputs` changes the parent output folder. Generation and evaluation of the example schedules are quick; no SA, ILS, GA, ACO or hybrid search is launched.

| Preset | Nodes | Topology seed | Directed links in this saved model |
|---|---:|---:|---:|
| small | 20 | 120 | 44 |
| medium | 30 | 130 | 82 |
| large | 40 | 140 | 152 |

Every preset uses 10 slots, 50 fixed training scenarios, and 100 independent test scenarios. Training and test RNG seeds are topology seed +1 and +2. Node/link indices in the exported files start at zero; scenario IDs in CSV start at one.

## What the simulator generates

- Synthetic node positions, floating-node drift radii and usable energy budgets.
- Directed candidate links with priorities, nominal rates, activation caps and demands.
- Scenario-specific link availability, rates and pairwise interference tensors.
- Hard-conflict exclusions based on node sharing and the training conflict-frequency threshold.
- Feasibility checks and objective evaluation for a supplied link–slot schedule.

Scenarios stay fixed during search. Conditions within one scenario stay fixed across all ten slots. Scenario ID is not a time axis, and 50 scenarios are not 50 candidate schedules. The runner exports the arrays returned by the existing model; it does not introduce independent slot-by-slot channel evolution.

## Files for each preset

| Output | Meaning |
|---|---|
| `instance_scenarios.npz` | Full numeric node/link arrays, hard conflicts, training/test availability, rates and conflicts, and the random example schedule |
| `nodes.csv`, `links.csv` | Node and directed-link attributes |
| `train_scenarios.csv`, `test_scenarios.csv` | Availability counts, mean rate including outages, and interference-pair counts |
| `example_schedule.csv` | One random feasible schedule; not an optimized result |
| `summary.json` | Seeds, dimensions, model fingerprint, constants, and training/test objective values for the empty and random examples |
| `network_topology.png` | Positions and directed candidate links |
| `training_scenarios.png` | Variation across the 50 fixed environmental scenarios |
| `example_schedule.png` | Link–slot matrix of the random feasible example |

Arrays `train_availability` and `train_rate_Mbps` have shape `(S,E)`; `train_conflicts` has shape `(S,E,E)`; the schedule has shape `(E,H)`. Test arrays use `S_test` in place of `S`. `positions_m` has shape `(N,2)`. Rates/demands use Mbps/Mb consistently with one-second slots. Loss values are priority weighted failed-attempt data volumes. Reported objectives are normalized; scalar F uses weights `(0.4,0.3,0.3)`.

## Use the exact same instance with an algorithm

The algorithms construct `Instance(N, seed)` from their own unchanged model copies. Matching nodes, seed and model settings reproduces the same benchmark instance and scenario arrays. The newly exported NPZ files are for inspection and reuse; the existing algorithms have not been changed to automatically read them. New research instances must use the same generator/settings for every method being compared.

```python
import numpy as np
from uowsn import Instance, LAM

inst = Instance(20, 120)
schedule = np.zeros((inst.E, inst.H), dtype=bool)
assert inst.check_feasible(schedule)
f, weighted_delivery, mean_loss = inst.full_eval(
    schedule, (inst.avail, inst.rate, inst.C)
)
print(f, float(LAM @ f))  # [1, 0, 0], scalar F = 0.4
```

The existing model file also contains the incremental `State` implementation and original local-search routines. The standalone runner uses only generation, feasible random construction and objective evaluation. Example files were generated for all three presets; deterministic regeneration, feasibility and incremental/full-objective agreement were checked when adding this folder. These checks do not constitute physical validation or a new algorithm-performance experiment.
