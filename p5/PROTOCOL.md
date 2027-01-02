# P5 literature audit protocol

The 29 December 2026 revision asks how often papers report perturbation implementations and, among papers testing robustness, whether test and training implementations match. The two tiers answer different questions. Inventory preparation and ICASSP domain review do not constitute a pilot, a formal sample or preregistration.

## Conference inventory

Use the conference edition year, regardless of indexing date. Retain official main proceedings for these 16 editions. ICASSP appears twice in each year below because one edition supplies two domain subsets.

| Conference group | 2022 | 2025 |
|---|---|---|
| Vision | CVPR, ECCV | CVPR, ICCV |
| Speech | Interspeech, ICASSP speech | Interspeech, ICASSP speech |
| Music | ISMIR, ICASSP music | ISMIR, ICASSP music |
| General machine learning | ICML, NeurIPS, ICLR | ICML, NeurIPS, ICLR |

Save the official lists and record each edition's source URL, retrieval date, count and main-track rule. Preserve lawful snapshots, checksums, source corrections and stable publication IDs. Keep original identifiers through sorting and link mirrors and preprints to the formal publication. Inventory counts precede eligibility screening. The plan's counts were estimates. Use the reconciled inventory documented in README.md. Publication-by-publication OpenAlex reconciliation and a complete eligibility census are no longer required.

Include all main-paper presentation formats. Exclude workshops, tutorials, standalone abstracts, demos, companion publications and separately designated non-main tracks. Retain evidence for withdrawals and retractions. Apply no language restriction. Seek language assistance or record uncertainty. Save CVF and OpenReview lists manually where automation is restricted. Do not bypass access controls.

## ICASSP domain review

Apply the same procedure to both years. AI reads titles and, when necessary, public abstracts to identify Speech, Music or Other. Preserve the first-pass label, evidence and uncertainty separately from human decisions. Human reviewers check all Music candidates and resolve uncertain records in the existing review queue. An unresolved record has no final domain until reviewed.

After all pending human domain reviews are complete, freeze the resulting Other pool. Use the registered ICASSP audit stream to select 200 unique records without replacement. Preserve the frozen pool, original AI labels and pre-audit human labels. Record each confirmed missed Speech or Music classification and apply the correction to the working domain lists. Report the observed missed-classification proportion as the number of confirmed misses divided by the original 200 audited records. Disclose findings and limitations. The audit cannot establish that the unaudited remainder is error-free.

For IEEE papers, AI may use only public titles and abstracts. Humans read full text through authorized institutional IEEE Xplore access. Do not send IEEE full text to AI or download papers in bulk.

Pool ICASSP speech papers with Interspeech and music papers with ISMIR within the corresponding year for Tier 1. Exclude ICASSP vision papers. Keep this audit separate from the Tier 2 negative-screen check and independent annotation overlap.

## Sampling design

### Tier 1 · Reporting completeness

Assess implementation reporting in empirical vision, speech or music ML papers using perturbations for data augmentation or testing. Compare 2022 with 2025.

| Conference group | Normal 2022 | Normal 2025 | Reduced 2022 | Reduced 2025 |
|---|---:|---:|---:|---:|
| Vision | 13 | 12 | 8 | 7 |
| Speech | 12 | 13 | 7 | 8 |
| Music | 13 | 12 | 8 | 7 |
| General ML | 12 | 13 | 7 | 8 |
| **Total** | **50** | **50** | **30** | **30** |

### Tier 2 · Robustness evaluation

For papers evaluating models under deliberate input perturbations, assess whether test and training implementations match and whether the paper reports this. Pool 2022 and 2025 within each target domain.

| Domain | Normal | Reduced |
|---|---:|---:|
| Vision | 33 | 20 |
| Speech | 33 | 20 |
| Music | 34 | 20 |
| **Total** | **100** | **60** |

### Domain assignment and overlap

The general ML group is a conference group in Tier 1. Determine the target domain from the main research question, then the primary experiment, then the first equally primary target in the abstract. Use the prediction target for audiovisual tasks. Record secondary tasks, ties and their resolution. Flag unresolved ties for independent review. A paper may appear in both tiers because they answer distinct research questions. Do not select a paper more than once within either tier.

**Pending human confirmation.** Specify how general ML proceedings enter the Tier 2 domain lists.

## Registration and randomization

Before drawing, write the 16-edition scope, eligibility rules, two tiers, quotas, fixed random seed and stopping rules into the registration. Obtain user approval before pushing or opening a pull request. Merge the rules and seed into `main` through a pull request before the 20-paper pilot or any sampling. A progress commit on the audit branch does not register the design. Keep the unified plan private and off GitHub.

Generate one master seed from a cryptographically secure random source and record it as a non-negative integer in the registration. Record the NumPy version and the canonical ordering below. Never reroll the seed or inspect candidate draws before preregistration. Do not substitute seeds, add samples or repeat draws to obtain preferred results.

For each input list, sort by stable record ID in ascending lexicographic order of its UTF-8 bytes. Record that order. For each stage and stratum, initialize a separate NumPy stream with `Generator(PCG64(SeedSequence(master_seed, spawn_key=(stage, group, year))))`. Use the fixed integer identifiers below, independent of execution order.

| Stage | Stage ID | Group ID | Year ID |
|---|---:|---|---|
| ICASSP Other audit | 1 | 0 | 0 |
| Pilot | 2 | Conference group | 0 |
| Tier 1 formal screening | 3 | Conference group | 2022 or 2025 |
| Tier 2 formal screening | 4 | Target domain | 0 |
| Tier 2 negative audit | 5 | 0 | 0 |
| Independent review | 6 | 0 | 0 |

Group IDs are 1 for vision, 2 for speech, 3 for music and 4 for general ML. Zero denotes a pooled or inapplicable dimension. Use `Generator.permutation(N)` once on the indices of each ordered list of length N. Follow that order for sequential screening or take the required prefix for a fixed-size audit or overlap. Preserve the source lists, counts, hashes, sampling code and resulting orders for replay. Keep the registered design fixed. Record decisions, reasons, reviewer pseudonyms and UTC timestamps in the restricted log.

## Timed pilot and workload decision

After registration, screen the target inventory sequentially in the seeded pilot order for each conference group until five eligible papers per group have been selected (20 total). Do not select by convenience. Exclude all 20 pilot papers from both formal samples before shuffling. Keep pilot identities, timings and outcomes separate. Examine disagreements and clarify ambiguous field definitions. Do not use pilot outcomes to optimize formal selection.

Record active annotation time for each pilot paper, including reading, evidence verification, applicable code inspection and annotation. Exclude unrelated interruptions. Before formal sampling, divide total active minutes by 20. If the arithmetic mean is **at least 30 minutes**, use the reduced allocations of 60 papers per tier. Otherwise use the normal allocations of 100 papers per tier.

## Screening and stopping

Screen in shuffled order within each cell. Never prefilter by keyword or skip papers. Record every screened ID and the reason and evidence locator for each exclusion. Preserve the original order and decisions. Stop screening a cell when its quota is filled. Stop all unfilled strata at **23:59 Taiwan time (UTC+8) on 8 January 2027**. Report achieved sample sizes and unmet quotas by stratum. Do not transfer unmet quotas across strata.

Determine eligibility before coding outcomes. Use the task and experimental intervention, regardless of library disclosure, code availability, model performance, effect direction or anticipated findings. A named qualifying policy or benchmark may establish use even when implementation details are missing. A repository dependency alone cannot establish use. Natural variation, merely discussed methods, unused options and unperturbed tests alone do not qualify.

- **Tier 1.** Read full text to assess experimental use, including methods, experiments, evaluation descriptions and relevant supplements. Examples include rotation, resizing, pitch or tempo changes, noise, reverberation, compression and composed augmentation.
- **Tier 2.** AI screens titles and abstracts for testing under perturbations. Humans review every positive. From the original N AI-negative screening decisions, randomly audit `ceil(0.10 × N)` using the separate Tier 2 negative audit stream. Preserve original screening decisions and record subsequent corrections separately. Use Tier 1 full-text evidence to estimate the share of robustness tests missed by title and abstract screening. Report that estimate.

Seek lawful alternate copies and independent review for inaccessible or disputed papers. Record uncertainty instead of guessing. Never replace papers because code is unavailable, reporting is incomplete, annotation is uncertain or results are inconvenient. Preserve corrections and their evidence. Include every screened paper, including exclusions, in an anonymized appendix.

**Pending human confirmation.** Resolve how inaccessible or unresolved entries affect sequential screening and how to handle repeated formal reports and post-selection eligibility errors. Clarify how corrected Tier 2 negatives affect filled quotas and define the Tier 1 missed-test estimator.

### Eligibility boundaries still pending human confirmation

The earlier draft proposed the following distinctions. They remain proposals, not settled exclusion criteria.

- Separate routine deterministic preprocessing from experimental transformations.
- Distinguish input or signal-feature perturbations from hidden-state or latent interventions.
- Determine coverage of adversarial inputs, source-conditioned generative edits and inherited corrupted benchmarks.
- Clarify which operations to code in mixed-domain or mixed-scope papers.

## Annotation and evidence

Record only the following substantive fields for each eligible perturbation operation. Attach an original supporting quotation and page number to each field in the private evidence records.

| Field | What to record |
|---|---|
| 1. Operation | Perturbation type |
| 2. Library or function | Whether the paper identifies the library or function |
| 3. Version | Whether the paper reports the implementation version |
| 4. Critical parameters | Whether applicable parameters are reported, including interpolation and antialiasing for images, algorithm and sampling rate for audio |
| 5. Implementation identity, Tier 2 only | Whether test and training use the same implementation. Record Same, Different or Unclear. |

For Tier 2 only, inspect available public code for implementation evidence. Distinguish code evidence from what the paper reports. Use Unclear when the evidence cannot establish an answer. Do not infer details in favor of the hypothesis.

AI assists screening and drafts annotations within the access limits above. The primary human reviewer verifies every draft annotation. Disclose AI assistance and the actual human checks, distinguishing annotation review from the sampled checks of negative screening decisions.

**Pending human confirmation.** Clarify operation-specific parameter applicability, documentation of missing disclosures and treatment of tests with no corresponding training perturbation.

## Independent review and reporting

Use the preregistered independent review stream to select `ceil(0.20 × N)` from the achieved formal sample of size N. A second human independently reannotates the selected key fields without seeing the primary answers or shared AI prefill. Neither reviewer sees the other's answers before submission. Preserve both original annotations and calculate and report agreement before reconciliation. Completion requires annotation of every sampled paper and agreement reporting for the overlap.

Report field-level proportions with Wilson 95% intervals. Present conference groups and target domains separately. For Tier 1, use the equal-weight mean of conference groups as the primary overall estimate. Report population-size weighting and the 2022 versus 2025 comparison as secondary results. Restrict Tier 2 claims to papers conducting robustness tests. Summarize the results in one manuscript table with supporting proportions.

Keep private records, quotations, source captures and reviewer identities outside the public repository. Preserve the distinction between the anonymized screening appendix and private research evidence.

**Pending human confirmation.** Specify whether a paper in both tiers counts once or twice in the independent review frame. If counted twice, distinguish the two entries in the canonical order. Confirm key fields, agreement calculation and disagreement handling. Define how operations aggregate to papers, the weighting denominators, within-group year weights, aggregate interval calculations and publishable appendix fields.
