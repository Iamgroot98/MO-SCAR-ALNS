# MO-SCAR-ANLS v0.1

A first working implementation of the proposed **Multiobjective Scenario- and Conflict-Aware Adaptive Large Neighborhood Search** scheduler. The user-facing name is MO-SCAR-ANLS; the earlier term report used MO-SCAR-LNS for the proposal. This package implements its adaptive version on the same synthetic UOWSN scheduling model.

## Run in VS Code

1. Extract the ZIP and open the extracted folder in VS Code.
2. Install Microsoft's Python and Jupyter extensions and select a Python 3.10+ kernel.
3. Open `MO_SCAR_ANLS_VSCode.ipynb` and run cells from the top. The notebook installs missing scientific packages in the selected kernel and runs a short search by default.

The dependency versions used for the included Python 3.12 trials are also recorded in `requirements-tested.txt` and result metadata. Same-seed reproducibility is checked in this environment; cross-version/platform roundoff can alter search trajectories.

Alternatively, in a terminal in this folder:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_hybrid
python validate_saved_results.py
python run_experiments.py
python analyze_results.py
```

`run_experiments.py` resumes the supplied completed checkpoint; it does not repeat finished trials. For another experiment, choose a new output filename:

```bash
python run_experiments.py --budget 20000 --runs 30 --workers 4 --output extended_results.json
python analyze_results.py --input extended_results.json --output-dir outputs_extended
```

This last command is a larger **new development experiment**, not a prevalidated paper benchmark. The analysis script accepts the input filename and output directory shown above. Running the original 15-trial study from scratch requires a different `--output` filename, or moving the existing checkpoint aside. Windows users should run the driver as a `.py` script; the notebook's direct single-search API uses no multiprocessing.

## Implemented components

- The original three normalized objectives: throughput shortfall, communication energy, and CVaR outage loss. Hard constraints and scenario generator are unchanged.
- A bounded nondominated archive (40 entries by default), with objective ties at 12 decimal places and exact three-dimensional hypervolume using reference `(1.05,1.05,1.05)`.
- Hypervolume-contribution truncation. The newly proposed point can be discarded, so pruning does not force a loss of retained hypervolume. There is no claim that the archive is a globally optimal Pareto front.
- Four destroy operators: random assignments, conflict-related assignments, losses in current tail scenarios, and energy-bottleneck assignments.
- Three repairs: sampled marginal greedy insertion, sampled regret-2 insertion, and exhaustive restricted subset repair.
- Adaptive, independently selected destroy/repair probabilities; exponentially updated segment scores; nonzero exploration floor.
- A new scalar search direction at each iteration: 90% Dirichlet-distributed positive weights and 10% the historical `(0.4,0.3,0.3)` direction. Every evaluated nondominated trial may enter the archive, including unselected repair trials.
- Simulated-annealing acceptance of the completed repair and occasional archive restarts.
- Optional warm-start projection, rescoring of supplied archive schedules on new scenarios, and an assignment-change limit relative to a previous schedule.
- Central accounting of full-schedule **search** objective evaluations, including initialization, destroyed cores, repair trial schedules, and exact-subset candidates.

The hybrid is adaptive LNS + a Pareto/HV archive + annealing acceptance + exact restricted repair. It does not call GA crossover or ACO pheromone construction. `aco.py` is included unchanged solely because it supplies the previously verified sparse objective evaluator and singleton-gain helper.

## Direct API

```python
from uowsn import Instance
from mo_scar_anls import Config, run_hybrid

instance = Instance(20, 120)
result = run_hybrid(instance, seed=6000, config=Config(budget=5000))
print(result['evaluations'], len(result['archive']), result['hypervolume'])
```

For a later snapshot with the **same directed-link and slot mapping**:

```python
import numpy as np
previous_x = np.asarray(result['best_x'], dtype=bool)
updated = run_hybrid(
    updated_instance,
    seed=7000,
    config=Config(budget=2000),
    warm_start=previous_x,
    initial_archive=result['archive'],
    max_changes=12,
)
```

Old objective vectors are never trusted: compatible warm-archive schedules are evaluated on the new training scenarios, charged to the new budget, and filtered for feasibility and stability. Initialization uses at most `initial_solutions` entries, not necessarily every supplied warm-archive schedule. If topology changes alter link identities, remap schedules before using this API.

Warm projection greedily retains compatible assignments. If this projection exceeds the change bound, the API raises an error; that error does **not** prove that no feasible bounded-change schedule exists. Intermediate destroy states are constrained to respect the change bound, which restricts the neighborhood. This is a synthetic per-snapshot update interface, not continuous sensor ingestion, hardware integration or a demonstrated real-time deadline guarantee.

## Exact repair: what is certified

The exact operator holds the destroyed core fixed and chooses at most seven candidate **addition** components `(link, slot)` by default (configurable up to twelve). All removed components are included when feasible; the destroy size is capped for this operator to reserve space for alternatives. It enumerates every feasible subset of that explicit pool and chooses a minimum weighted cost among them, including the unchanged core. The full scenario-based objective is evaluated, not a linear approximation.

The candidate pool is reduced near budget exhaustion so all its feasible subsets can still be evaluated completely. Records contain the core's active indices, component pool, search weights, feasible subset count, selected mask and restricted minimum. Zero-component certificates are trivial and excluded from the nontrivial exact-repair count in summaries.

**The certificate applies only to that listed fixed-core subproblem.** It does not certify optimal repair over all link-slot choices, the complete destroyed region, the original scheduling problem, or the global Pareto front.

## Accounting and indicators

`evaluations` is exactly the configured number of feasible search-candidate objective computations. Cached archive restarts do not recompute an objective. Diagnostic scenario-success calculations for tail removal are counted separately as `diagnostic_calls`. Analytical singleton-gain heuristic calculations are also outside this full-schedule counter; their invocations are not separately logged in v0.1. The counter does not measure every underlying objective-related arithmetic operation. Optional dense verification and post-run training/test validation are outside the search budget. Wall time includes search bookkeeping/HV calculations and is contextual only.

The previous SA/ILS/GA/ACO study used different search-counter conventions. The 5,000-evaluation prototype trials are not directly comparable with its 20,000-counter scalar-optimization achievements. This package makes no cross-algorithm superiority claim.

Archive dominance and hypervolume use objectives rounded to 12 decimals for numerical ties; stored/reporting objective vectors remain full precision. A fixed reference point is used throughout each run. `best_scalar` is the best *observed* historical weighted sum, monitored separately; it may correspond to a point that archive truncation did not retain.

## Initial validation and limitations

The included checkpoint contains:

- Nine full-hybrid development trials: three seeds on each original small/medium/large instance, 5,000 search objective evaluations per trial.
- Six small-instance ablations: three seeds with fixed operator selection and three with exact repair disabled, at the same search-call budget.
- One changed-scenario warm-start demonstration at 2,000 evaluations with a limit of twelve assignment changes.

Every final archive schedule and scalar monitor was independently checked for feasibility and agreement with full model evaluation; holdout objectives were computed only after each search finished. Ten unit tests include independent hypervolume verification by inclusion-exclusion, archive truncation, exact-repair verification by an independent enumeration oracle, budget edge cases, deterministic reproducibility, adaptive probabilities, warm-archive rescoring and stability cases.

The initial means show higher final HV than initialization on each instance. The three-seed ablations do **not** demonstrate a benefit from adaptation or exact repair, and the prototype is not yet competitive with the earlier tuned scalar methods at their monitored weighted point. These instances were used for software development; they are not an untouched confirmatory benchmark. No parameter tuning or statistical significance test is claimed. Separate benchmark instances, more seeds, fair Pareto-method baselines and ablations, and evaluation of larger neighborhoods are next research steps.

The existing consolidated IEEE report is retained as the historical record of completed assignments; this package is a separate implementation milestone and does not silently rewrite its experimental claims.

## Files

- `mo_scar_anls.py`: search controller, operators, exact repair, stability support and accounting.
- `pareto.py`: nondominated archive and exact 3-D hypervolume.
- `uowsn.py`, `aco.py`: unchanged simulator and shared evaluation/heuristic helpers from the previous source package.
- `test_hybrid.py`, `validation_tests.log`: tests and completed test output.
- `validate_saved_results.py`, `validation_saved_results.log`: independent audit of all saved archive schedules, held-out scores, source hash and evaluation accounting.
- `run_experiments.py`, `initial_results.json`: resumable initial study and complete records.
- `analyze_results.py`, `outputs/`: descriptive summaries and figures.
- `IMPLEMENTATION_NOTES.md`: formulas, search configuration and boundaries of the claims.
- `MO_SCAR_ANLS_VSCode.ipynb`: executable notebook walkthrough.

## Background references

The implementation is problem-specific. It borrows the adaptive destroy/repair idea from Ropke and Pisinger's ALNS work, not its original pickup-and-delivery operators or acceptance/tuning parameters:

S. Ropke and D. Pisinger, “An adaptive large neighborhood search heuristic for the pickup and delivery problem with time windows,” *Transportation Science*, 40(4), 455–472, 2006. DOI: https://doi.org/10.1287/trsc.1050.0135.

The three-dimensional hypervolume calculation measures the union of minimization boxes bounded by a fixed reference point. It is implemented directly here and checked against an independent inclusion-exclusion oracle.
