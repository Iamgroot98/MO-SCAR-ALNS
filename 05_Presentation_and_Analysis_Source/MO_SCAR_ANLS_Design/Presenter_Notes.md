# MO-SCAR-ANLS presenter notes

29 November 2026

## Slide 1: MO-SCAR-ANLS

This presentation summarizes the implemented v0.1 scheduling method and verified results. The short main deck presents the essential design. The separate appendix preserves full parameter tables, the actual fifty-scenario sample, earlier results and references.

## Slide 2: Optimization objectives

The system objectives are all minimized and represent average priority-weighted service shortfall, scheduled communication energy and adverse-scenario failed-attempt loss. The candidate is a binary link-slot assignment matrix. Success requires availability and zero modeled interference. Energy charges 10 J at the transmitter and 1 J at the receiver for every attempt, including failures. CVaR averages the five largest training losses at confidence level 0.9. Delivered data is capped by link demand. Unscheduled demand contributes to shortfall but not failed-attempt loss, so the empty schedule remains the endpoint (1,0,0). These are optimization objectives; the following slide states the research question and experimental objectives.

## Slide 3: Research gap and study objectives

The requested project baselines are the earlier SA, ILS and GA, not NSGA-II or an external MO-ALNS. They optimize the identical historical scalar on the same model and fixed topology seeds. The hypothesis is useful multiobjective alternatives while retaining competitive scalar quality under controlled computation. Existing hybrid runs are single observations and the saved SA/ILS budget counters count attempts rather than precisely the same full objective-call units. A matched repeated study is required before a performance claim. Pareto quality requires a separately specified fair set-based evaluation; a thirty-run union cannot simply be compared with one hybrid archive.

## Slide 4: Algorithm flow

The flow separates the current trajectory from retained trade-offs. Initialization already evaluates candidates and updates the archive. Each iteration may restart from a uniformly sampled archive entry, draws a scalar direction and independently selects one destroy and one repair operator. The core and all feasible repair trials enter the central evaluator and archive. SA acceptance controls the next current state only. Adaptive rewards use archive improvement over the entire iteration. The loop stops at its configured evaluation budget rather than at a convergence test.

## Slide 5: Destroy and repair rearrange a feasible schedule

One destroy and one repair method execute per iteration. Destruction frees slots and energy while preserving a core. Repair components are feasible link-slot additions; removed assignments are considered first. Greedy and regret repair evaluate full scenario outcomes for sampled additions. Regret compares best and second-best sampled placement costs among improving links. Exact repair enumerates a bounded pool, which yields a restricted certificate only. All evaluated cores and alternatives can update the archive.

## Slide 6: Main search settings bound the work per iteration

Initial construction is feasible random insertion followed by thinning. The initial trajectory uses historical weights 0.4, 0.3 and 0.3. Removal is at least one when possible and capped at three for exact repair. The candidate pool samples up to two new slot alternatives per link. The chosen direction changes each iteration and guides both repair and acceptance. These settings have computational rationales but have not been selected through systematic hybrid tuning.

## Slide 7: Acceptance, learning and retention have separate roles

Archive updates occur for every evaluated schedule before the final acceptance decision. The archive uses a capacity of forty and reference point 1.05 in each objective, removing the smallest marginal hypervolume contributor on overflow. Operator rewards include hypervolume gain, insertion and acceptance, normalized by full-schedule calls. The reaction factor is 0.2, uniform exploration mixture 0.1 and weight floor 0.05. Temperature uses consumed calls divided by the configured total budget, so changing the budget changes the trajectory.

## Slide 8: The general problem is hard; search work is budgeted

The hardness argument allows a supplied general conflict graph, one slot, identical available rates and sufficient energy. Selecting the largest compatible link set is then Maximum Independent Set. This does not automatically establish hardness for a particular geometric generator. The runtime expression describes main dense evaluation work rather than a tight bound for the complete algorithm. Exact subset trials already consume B, so no extra factor of 2 to the seventh should multiply that expression. The current archive overflow routine adds an upper bound of order A cubed log A, with A the archive capacity.

## Slide 9: The million-evaluation run improved the retained set

This is one completed run on the small instance, with a million objective evaluations and 15802 iterations. Higher hypervolume means a better retained set under the chosen normalization and reference point. The fixed historical scalar is lower-is-better and reaches 0.341820. The 49.92 percent gain is relative to this run initialization, not relative to another algorithm. The scalar stabilizes before the archive because improvements in other trade-off regions need not improve the fixed weighted sum. Runtime is contextual to the execution environment.

## Slide 10: Schedules offer different service--energy trade-offs

The plotted schedules use the fifty training scenarios. Every retained schedule was also evaluated on one hundred independent test scenarios; the next slide gives the historical-best holdout results. The star schedule was pruned from the bounded archive and stored separately. Lower shortfall means more delivered weighted demand. Lower energy means fewer communication costs. Color shows failed-attempt tail loss. The maximum-service archived point has about 59.04 percent training weighted delivery; the historical scalar best has 46.48 percent. The demand normalization bound may be unattainable.

## Slide 11: The results also expose limits of the current design

The last HV gain occurs at iteration evaluation 999727, so late gains are nonzero despite practical stabilization. The second half-million calls add approximately 0.568 percent HV with no scalar-best improvement. The historical-best CVaR increase is about 38.16 percent relative, but its absolute increase is 0.014266 and it is not a packet-loss probability. With only five training and ten test tail observations, sampling stability needs investigation. The operator-floor analysis finds 742 of 791 destroy and 747 of 791 repair snapshots with every weight at 0.05, implying uniform probabilities then. This is a mechanical observation, not proof that any alternative setting would be superior.

## Slide 12: Previous SA, ILS and GA: historical comparison

The prior report and raw records contain thirty SA, thirty ILS and thirty GA outcomes per instance, all at nominal budget twenty thousand. The model file is byte-identical to the hybrid model. The small training means and sample standard deviations are computed directly from the raw final scores. The hybrid twenty-thousand result is from the executed notebook with seed 6000, not a checkpoint of the million run. It is worse than all three baseline means for the historical scalar, but one run cannot establish an algorithm-family ranking. The million result is also one run and uses fifty times the nominal budget. Its scalar lies between the prior SA/ILS and GA means; this does not demonstrate a fair-budget advantage over GA. Its test scalar 0.347438 is worse than the prior test means: SA 0.345394, ILS 0.345717 and GA 0.346123. No p-value or significance claim is made. SA and ILS count attempted moves and extra initial objective calculations differently from GA and the hybrid. New repeated runs with common full-evaluation accounting are needed. The old fixed-weight methods return scalar-focused outputs, so hypervolume comparisons require an explicit common reporting protocol rather than pooling thirty final outputs against one hybrid archive.
