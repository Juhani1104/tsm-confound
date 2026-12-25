# Analysis plan · draft 0.1

## Population and endpoints

Inference concerns eligible studies in reconciled editions, conditional on the approved scope. Report the flow from official entries to unique publications, exclusions by reason, unresolved cases, eligible populations, selection, replacements and observed outcomes by domain. No estimate of augmentation uptake among all ML publications follows from this sample.

Two proposed co-primary paper indicators, each requiring every applicable operation to pass:

1. Explicit reporting completeness. Identify the implementation (named library with function or unambiguous custom specification), exact applicable software versions and all required processing keys from paper and supplements. Only ER contributes positive evidence.
2. Historical implementation verifiability. Recover the implementation, versions and effective settings from unambiguous ER, exactly linked VC or both, including validated version-specific defaults. Require no unresolved contradiction. This is documentary recoverability, not a reproduction run.

Assign pass if all applicable components pass, fail if any required component is demonstrably missing under complete review, unknown if otherwise indeterminate, and NA if no components apply. NR alone cannot establish historical non-verifiability without reviewing code. Preserve unresolved and conflicting flags even alongside a known failure. Report tool, version, parameters, code accessibility, exact linkage and supplementary code recovery separately. Compare plausible vs exact linkage only as sensitivity analysis.

Secondary paper outcomes describe matched, different, mixed and unclear designs among papers with comparable train and evaluation operations, plus controls documented. At least one verified match and one verified difference gives mixed. A partial pattern with unresolved pairs stays unclear unless already mixed. Tabulate absence of comparable interventions separately. Report indicators without a composite risk score or causal interpretation.

## Aggregation and uncertainty

For paper i and endpoint define A_i as applicable, Y_i as verified success and U_i as unresolved with known applicability. Report unknown applicability separately from U. An inaccessible code channel is UV. A documented lack of a release can support a public-material gap only after the prescribed search. The unit is a retained canonical paper per study under the draft deduplication rule, not every venue entry. Report raw counts for yes, no, unknown, and NA. Give known-case Y/(A-U), identification bounds [Y/A,(Y+U)/A] using sums and the unresolved share. A bound endpoint is not a coded failure. For unknown applicability report counts separately and widen bounds by allowing all such cases to enter as failures or successes. Suppress ratios with zero denominator. Report full distributions even when a binary summary is unavailable.

For each domain h use weight w=N_h/n_h under the original draw. Report domain estimates, equal-domain mean (only with all three defined), and population ratio sum(wY)/sum(wA) using the relevant denominator for each estimate. Fixed domain population shares apply directly only to unconditional paper means. For unequal applicability, weight numerator and denominator separately. Show denominators and weights. Do not weight to an unreconciled population or treat replacements as ignorable by default.

Operation-level results are secondary. Report both the average within-paper proportion (equal paper contribution before design weighting) and pooled operation ratio (paper weight times counts). Always use papers as clusters. Repeat with any-operation success to expose effects of pipeline length.

For unconditional binary proportions show descriptive Wilson 95% intervals per domain and finite-population design estimates. For a ratio R of weighted totals use paper residuals e_i=y_i-R a_i. Estimate variance by sum_h N_h²(1-n_h/N_h)s²_e,h/n_h divided by the squared estimated denominator total. For macro means sum independent domain variances divided by nine. Report 95% linearized intervals with limitations for sparse cells, avoid zero-width claims for rare events, and suppress variance where a non-census stratum has fewer than two observations. Missing-data bounds address a different uncertainty. Describe sensitivity to incomplete editions, alternative domain ties and inaccessible code. No confirmatory domain tests or multiplicity-dependent claims planned.

## Reliability

Before adjudication compare the independently selected human subset against the locked manual. Report sampled vs completed overlap per domain, detection disagreements, confusion matrices, observed agreement and Cohen's kappa per nominal field. Report ordered weighted kappa only for ordered none/partial/complete, separately reporting unclear and NA. Report undefined kappa as undefined. Use paper-cluster resampling within domain for exploratory reliability intervals, documenting resampling randomness, replicates and degenerate replicates. With about 24 papers emphasize raw counts. Compare final paper IDs and overlap IDs to the separately verified draw before analysis. Record all deviations.
