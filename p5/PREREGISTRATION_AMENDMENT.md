# P5 preregistration amendment for stages 2–6

This amendment takes effect when merged into main. It resolves the pending sections of the registered protocol for stages 2–6. All other requirements remain in force.

## Scope

The master seed was publicly disclosed before eligibility criteria were finalized. To prevent the known seed alone from determining downstream orders before public registration of those rules, combine it with a single future public value after this amendment merges. Preserve the registered master integer, NumPy 2.3.5, PCG64, stage/group/year identifiers, allocations and screening procedures in [the protocol](PROTOCOL.md) and [the original registration](PREREGISTRATION.json). For stages 2–6 only, the initialization below supersedes the original seed-only expression.

Stage 1 remains governed by [PR #26](https://github.com/Juhani1104/tsm-confound/pull/26). Its input is the original 3,831-record Other population. Its seed, digest, permutation, sample and human decisions remain unchanged. Downstream lists use the corrected ICASSP inventory (145 Music, 1,194 Speech, 3,827 Other).

## Public randomness after merge

Use GitHub's recorded `merged_at` for the PR merging this amendment into `main`. Let T be that UTC instant in Unix seconds. Use League of Entropy mainnet **quicknet**, chain hash `52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971`. [Chain information](https://api.drand.sh/52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971/info) specifies G = 1692803367 and P = 3 seconds. [Round 1 starts at genesis](https://docs.drand.love/docs/specification/).

Round n is scheduled at G + (n − 1)P. Use **n = floor((T − G) / P) + 2**. The preceding scheduled time must be at or before T and the selected time strictly after T. A merge exactly on a round boundary selects the next round. Use neither the original audit merge nor a commit, retrieval or local clock timestamp.

Only after merge, retrieve the exact numbered response at `https://api.drand.sh/{chain_hash}/public/{n}`. Check its round against n, verify the quicknet signature against the network public key and confirm the response randomness equals the SHA-256 digest of the signature bytes. Archive the unmodified response bytes and record the amendment PR and merge timestamp, network name and chain hash, round, original randomness hex, integer R and resolved public verification URL. If unavailable or inconsistent, leave stages 2–6 blocked on that exact round. Never substitute another round, use latest, or compare candidate values.

```python
R = int(drand_response["randomness"], 16)
seed = np.random.SeedSequence(
    [master_seed, R],
    spawn_key=(stage, group, year)
)
rng = np.random.Generator(np.random.PCG64(seed))
```

Read the registered master seed as an exact integer. Use the same R for every downstream stream. For each list, sort stable IDs by ascending UTF-8 bytes and apply one `rng.permutation(N)` as registered. Do not preview or reroll.

## Candidate inventory commitments

SHA-256 covers each sorted list of compact JSON arrays `[record_id, group_id, conference_year, original_title]`, using integer group and year, Python `json.dumps(row, ensure_ascii=False, separators=(',', ':'))`, UTF-8 without BOM, one LF after every row including the last. These are pre-pilot candidates, before eligibility screening. All lists and per-paper evidence stay private.

Use the protocol's conference grid and reconciled lists, including NeurIPS conference-track records only, the ICLR 2022 program, ICLR 2025 proceedings and replacement CVPR 2025 capture. Route ICASSP by corrected labels, retaining only Speech and Music. Groups are vision 1, speech 2, music 3 and general ML 4. Cell names below are group-year. The specialist component comprises groups 1–3. The general component is group 4. Their sorted union is Tier 1.

| Inventory | Unique IDs | SHA-256 |
|---|---:|---|
| tier1 | 30462 | `7acdfe67f8c114cc2c92e7e4f3076678eaa625ffbe8fd189ff10ff95ae00d159` |
| specialist (Tier 2 combined) | 13144 | `44777a7939a9952587fe03b7118974ae26fe2404e1299be54c80d9c3ed88bd22` |
| tier2-1 · vision | 9291 | `e925bc4dbce05eccb0d920bbe420b165b72a9d9f730a85d95278783d73f4302d` |
| tier2-2 · speech | 3496 | `e4c632d567f2dd04972d439b495c8b2261a662c26a189a5a85827149477cfe0d` |
| tier2-3 · music | 357 | `14a887146aa6e873fb928743bb2f0529133e4f43f4138b7c5cd31a4ae15724f1` |
| general | 17318 | `ef9e3358aa52a0522e7348d7bea81227ff6a775d30813e51e6a61946e327bb18` |
| 1-2022 | 3719 | `0b38b0b0874b1352dcdcdc6dc20ca2c6a5660e5d051c40181c69e5bc7a97e5dd` |
| 1-2025 | 5572 | `a28c189de12aa21c6992b64c40f4203ffa09e942fb2e37dbaab4dababb127c9b` |
| 2-2022 | 1710 | `a7c13f1f3540b337bb53ecbfb63968ea8d7b036e5ec58574503b9a0ed2f70078` |
| 2-2025 | 1786 | `3b0882a4561ac6ff6b408f47840fbbf19619b1e9d257c82d740b28949cbf0e09` |
| 3-2022 | 171 | `086e95a15a51b3d1acb9f5419fbfc52468b57bc1686cc7f9a3574809e3c7741f` |
| 3-2025 | 186 | `cc83d54396c9d476eecfb16c21a4463b3b714f8d48810c1299e592922fbc8239` |
| 4-2022 | 4999 | `2b16a0e45056d5fba649da7578f1ba468ee9ef7759e9aa0283a93f4d7bcf9edc` |
| 4-2025 | 12319 | `1f936f5d635a39105f6eacb7dac092e25e2b64354d0c7b5fe67c698df67c6a7c` |

Tier 2 uses exactly the specialist union, partitioned by the registered conference group IDs and pooled across years within each domain. General ML remains in Tier 1 only. This avoids subjective pre-shuffle routing of general ML papers. Tier 2 results describe robustness-testing papers in the specialist population only.

## Inclusion and exclusion criteria

Apply the main-proceedings, edition, format, provenance and target-task rules in the protocol. Exclude workshops, tutorials, standalone abstracts, demos, companions and separately designated non-main tracks. Exclude ICASSP vision and Other records. No language or keyword prefilter. Identify the main target by research question, primary experiment and then first equally primary target in the abstract. Record ties and seek independent review for unresolved cases.

Tier 1 requires empirical vision, speech or music ML with experimental perturbation for augmentation or testing. Tier 2 requires evaluating model performance under deliberately altered inputs. Training augmentation alone does not qualify for Tier 2. Actual use of a named qualifying policy or benchmark can suffice without library details. Natural variation alone, discussion alone, unused options and unperturbed evaluation alone do not qualify. A dependency alone cannot establish use. Preserve eligibility-first screening, access limits, exclusion reasons and uncertainty. Do not condition selection on reporting quality, code availability or outcomes.

Apply the registered experimental input-perturbation definition. Routine deterministic preprocessing or feature extraction alone is insufficient. For transformations of input features, adversarial or generative methods and inherited benchmarks, assess the actual in-scope intervention on the input or its signal representation. A method label, hidden-state change or generation of unrelated examples alone does not establish that intervention. In mixed papers code each qualifying operation separately with its evidence. Do not extend the scope to unrelated categories.

## Screening and corrections

Keep all IDs and screening decisions, exclusion reasons, evidence locators and corrections. Collapse duplicate IDs. Link mirrors and preprints to the formal publication. For confirmed repeated reports of the same study, retain the earliest eligible main publication, breaking ties by ascending stable ID in UTF-8 byte order. Retain distinct new experiments separately. Document the mapping and evidence. Do not merge records solely on title similarity.

Record inaccessible and unresolved cases separately and retain their positions. Seek lawful alternatives and independent review as registered. Continue in order without counting unresolved cases as eligible or confirmed negatives. Preserve the original screening log and ranks. Apply confirmed eligibility corrections at the original rank. Recompute the eligible prefix up to quota in the same order. If a replacement is required, continue at the next unexamined position in that stratum subject to the same deadline. Do not redraw, transfer quotas or replace a paper for incomplete reporting.

## Downstream construction

| Stage and key | Input and selection |
|---|---|
| 2 · (2, group, 0) | Pool the two years within each conference group. Screen sequentially to five eligible papers per group. Eligibility for either tier suffices within its registered population. Retain the 20 selected pilot IDs for exclusion. |
| 3 · (3, group, year) | Remove the 20 pilot IDs from Tier 1 by exact ID before shuffling each group-year cell. Do not remove other screened IDs merely for appearing in the pilot order. |
| 4 · (4, domain, 0) | Remove the same pilot IDs from Tier 2, pool both years per domain, and retain cross-tier overlap. No duplicate selection within either tier. |
| 5 · (5, 0, 0) | Pool the original Tier 2 AI-negative decisions from the sequential screen before audit corrections. Exclude unresolved and inaccessible cases. Take the first ceil(0.10 × N) from their independent permutation. Preserve original decisions alongside corrections. |
| 6 · (6, 0, 0) | Use one annotation record per (stable paper ID, tier) in the achieved formal sample after corrections. Exclude pilot papers. Sort by ID bytes, then numeric tier. Take the first ceil(0.20 × N) from the independent permutation of these N records. Preserve independent submissions and report agreement before reconciliation. |

Use the registered active-time mean across 20 pilot papers. At least 30 minutes selects both reduced allocations. Otherwise use both normal allocations. Retain the exact Tier 1 cell quotas and Tier 2 domain quotas, January 8, 2027 23:59 UTC+8 cutoff, sequential screening and prohibition on quota transfers. No pilot-dependent or annotation-dependent list is represented as already observed.

## Evidence, independent review and reporting

Retain the five registered fields and their applicability. Record operation type, library or function, version and applicable critical parameters (including image interpolation and antialiasing, or audio algorithm and sampling rate). In Tier 2 also assess training versus test implementation identity. Inspect available public code only as registered and distinguish it from paper disclosure.

Use **Not applicable** when the field has no counterpart or does not apply, **Not reported** for an applicable item absent from the reviewed material, and **Unclear or unverifiable** when the evidence does not support a determination. Never infer undocumented parameters. Explicitly record absence of a corresponding training operation as Not applicable. Use Same, Different or Unclear only for applicable comparisons. Retain quotations and page locators for supporting evidence. For omissions document the relevant sections and pages checked. Preserve access gaps without fabricating quotations.

Independently reannotate the registered key fields for each selected tier-specific record. Selection for one tier does not cover another. Preserve separate locked submissions, reviewer independence and original annotations. Report observed field-level agreement with counts and denominators before reconciliation, showing missingness and uncertainty explicitly. Preserve disagreements and resolutions.

Report the observed missed-positive fraction as confirmed misses divided by the number of audited negatives. Report both counts and unresolved outcomes. Do not interpret this as the fraction missed among all robustness papers. Separately use Tier 1 full-text evidence to assess title/abstract misses among full-text-confirmed robustness tests with comparable screening evidence. Disclose comparison coverage and gaps.

Retain per-operation evidence and distinguish operations from papers in all denominators. Report field proportions with Wilson 95% intervals by conference group and domain as registered. Retain the equal-group Tier 1 primary analysis, population-weighted secondary analysis and secondary 2022–2025 comparison. Identify the populations and weights used. Do not treat quota counts as eligible population sizes or a pooled proportion as an equal-group mean. Preserve the anonymous appendix covering all screened papers and exclusions. Keep source material, private records and reviewer identities outside Git.
