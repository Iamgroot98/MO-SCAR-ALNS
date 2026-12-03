# Implementation notes

## State and objective

The candidate is the original Boolean matrix `x[e,t]`. Its normalized objective vector is `(throughput_shortfall, energy, CVaR_loss)`, all minimized. Training scenarios are fixed during a search. No holdout information influences candidate selection, operator weights, archive updates, acceptance or initialization.

The original model has an intentionally Pareto-optimal empty schedule. No new minimum-service constraint or change to the term-paper objective was introduced. This limits the practical interpretation of energy/risk endpoints and is carried through from the earlier formulation.

## Iteration

1. With probability 0.25, restart from a uniformly selected retained archive point (using its already evaluated current-snapshot objectives).
2. Draw a positive scalar direction: Dirichlet(1,1,1) with probability 0.9, otherwise the historical weights `(0.4,0.3,0.3)`.
3. Independently select destroy and repair operators.
4. Remove up to `min(8, ceil(0.25 * active_assignments))` assignments, at least one if removal is possible. Exact-subset repair caps removal at half its component-pool limit. In bounded-change mode, removal keeps intermediate states stable.
5. Evaluate the destroyed core, and apply sampled greedy, sampled regret-2 or restricted exact repair. Every feasible trial receives a counted search objective evaluation and is offered to the archive.
6. Accept the completed repair if its scalar cost under this iteration's direction is no worse than the parent; otherwise accept with probability `exp(-delta/T)`. The temperature decays geometrically from 0.01 to 0.0001 with the used evaluation fraction.
7. Update credits for both selected operators. At each twenty-iteration segment boundary, update their selection weights.

This acceptance rule uses a changing search direction. It is a heuristic exploration mechanism, not a classical fixed-energy SA chain with convergence guarantees. Archive updates are independent of trajectory acceptance.

## Destroy criteria

- **Random:** uniform random ordering of active assignments.
- **Conflict-related:** relatedness to an active seed through the hard-conflict graph, mean scenario conflicts, and common time slot, plus small random tie breaking. It can target linked choices across different slots.
- **Tail-scenario:** recompute successes on the current schedule, identify the worst five training-loss scenarios, and prioritize active assignments with high weighted failure frequency in those scenarios.
- **Energy bottleneck:** prioritize assignments whose transmitter/receiver have high used-budget fractions.

## Repairs

The singleton-gain calculation used to rank components is analytical auxiliary work outside the full-schedule search-evaluation counter; these heuristic invocations are not separately logged in v0.1.

The sampled candidate pool includes feasible removed assignments first, then feasible alternatives ranked by a noisy combination of the verified singleton gain and conflict-relatedness. At most two sampled slots per new link are included. Greedy insertion evaluates the sampled alternatives and chooses the best improving weighted objective, for up to four insertion rounds. Regret-2 compares each sampled link's best and second-best slot cost; with one sampled slot it uses the core's current cost as the second alternative. It chooses the greatest regret among improving links. This is an approximate sampled regret repair, not a scan of the full neighborhood.

Exact-subset repair enumerates all feasible additions from its selected pool and optimizes the same weighted full model for that restricted set. It does not use an integer-programming solver or approximate objective. Limiting the pool is an explicit computational restriction. Complete certificates describe this restriction exactly.

## Adaptive credit

For an iteration using `n` objective calls, let `dHV` be the nonnegative retained archive hypervolume improvement, `new` indicate at least one retained new point during the iteration, and `accepted` indicate trajectory acceptance. Credit is

```text
(5 * I(dHV > 1e-13) + 2 * I(new) + 0.5 * I(accepted) + 100 * dHV) / max(1,n)
```

This cost-normalized credit is a prototype design choice, not the original ALNS score schedule. Both selected operators get the same pair credit, so their individual causal contributions are not isolated.

For used operators at a segment boundary:

```text
weight <- max(0.05, 0.8 * weight + 0.2 * mean_segment_credit)
probability <- 0.9 * weight / sum(weights) + 0.1 / number_of_operators
```

Unused operators retain their weights. The minimum mixture preserves a positive chance of sampling each available operator. Fixed-selection ablation keeps the probabilities uniform.

## Bounded archive

Dominance/ties and HV use twelve-decimal objective keys. A new point replaces any points it dominates. If the capacity is exceeded, compute each point's exact marginal HV contribution and discard a minimum-contribution point, allowing the new point to be discarded. The new point's contribution bounds the loss of this pruning operation, so retained HV cannot fall in exact arithmetic. A numerical guard rejects an update that would lower HV beyond rounding tolerance. Capacity does not preserve every objective extreme explicitly. Candidate-search evaluations are not charged for geometry calculations.

## Per-snapshot update scope

The caller supplies the current model instance and, optionally, a previous/reference schedule. The demo generates new training/test channel scenarios and rebuilds hard conflicts while preserving node/link identities and nominal demands. Archive entries are rescored on the new training sample. The hard stability check is assignment Hamming distance relative to the reference schedule.

A greedy projection can fail to find a schedule within a small change bound even when a different feasible projection might exist. The error message distinguishes search failure from an infeasibility proof. The current implementation has no asynchronous sensor pipeline, model-predictive timing controller, automatic link-ID remapping, distributed execution or deadline guarantee.

## Interpretation of results

The current run set is a development check, not a replication of a published hybrid scheduler or a completed research validation. Three-seed means/SDs and plots are descriptive only. The scalar monitor is not the sole multiobjective search criterion. Comparisons with the earlier fixed-weight single-objective records would require matched budgets and a prespecified set-based evaluation protocol. A fair benchmark should include Pareto-based evolutionary baselines such as NSGA-II and stronger initialization/reference methods, not only the earlier scalar points.
