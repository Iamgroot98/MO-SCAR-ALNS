# MO-SCAR-ANLS: short presentation

29 November 2026. The main presentation contains 12 slides. The separate optional parameter appendix contains 9 reference slides. The supplied SimpleDarkBlue theme remains unchanged.

Compile `MO_SCAR_ANLS_Design.tex` twice with pdflatex for the main deck. Compile `MO_SCAR_ANLS_Parameter_Appendix.tex` twice for the optional reference appendix. Compile `Presenter_Notes.tex` for the speaking notes.

The appendix retains the model assumptions, complete 18-field configuration, internal and numerical constants, optional rescheduling settings, actual fifty-scenario table, early ablations and references. The included CSV and NPZ files preserve full scenario summaries and arrays. The parameter register is complete and its reference column points to the optional appendix. Existing evidence files and plot scripts remain available.

All results derive from previously supplied runs. No optimizer experiment was repeated. The million-evaluation run is distinct from the unfinished five-million screenshot. Independent historical-best test objectives were computed during the earlier update. Complete traces and provenance remain included. The previous detailed slide content is retained as evidence, rather than shown in the main presentation.

The dense complexity expression describes principal objective-evaluation work, not a tight full-program bound. NP-hardness applies to the general conflict-graph formulation; realizability under the specific geometric generator has not been separately proved. Parameter values remain prototype assumptions or defaults. Single-run stabilization and adaptive-floor findings are not global convergence or superiority claims.

Theme author: Pin-Yen Huang. Source: https://github.com/pm25/SimpleDarkBlue-BeamerTheme (Unlicense).

## Objectives and research-gap revision
Slides 2 and 3 distinguish optimization goals from the targeted research question. The proposed contribution requires matched NSGA-II/MO-ALNS comparisons; it is not a demonstrated advantage or a completed literature-novelty proof. The main presentation remains twelve slides.

## Previous-project comparison
The current research question and final slide use SA, ILS and GA. The raw-record summary is in evidence/previous_SA_ILS_GA_summary.csv. Read previous_comparison_scope.md for unequal counter semantics and single-hybrid-run limits. No new matched benchmark has been run. Previous external-benchmark suggestions remain background possibilities, rather than the current comparison target.
