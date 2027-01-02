# Annotation manual · draft 0.1

Use schema.json field order, key, optional, enum and foreign-key declarations with templates/. UTF-8 CSV, dates YYYY-MM-DD UTC, stable case-sensitive ASCII IDs. No row numbers as IDs. Empty optional values mean no stored value, never false. Document unknowns in evidence. Keep private reviewer identity mapping separate.

## Units and workflow

- inventory records a publication, title, authors, bare lowercase DOI if known, stable URL, optional PDF, retrieval endpoint and date. Confirm track from official evidence. Replace unresolved placeholders during review. screening holds one final eligibility decision with reason, secondary domains if relevant, reviewer and locator. dedup maps every ID including self-maps. candidates only suggests pairs. frame uses the retained record ID as paper_id.
- independent records one immutable annotation submission per paper, reviewer and round. Use unique annotation_id across reviewers. actor is human for unaided independent extraction, ai_assisted for human review of generated work or model suggestions, ai_generated for machine output. Record locked submission date and codebook version. Keep files separate until both reviewers submit.
- papers is one paper assessment per annotation_id. Check the paper, supplements, author-linked artifact and official repository at a fixed access date. available requires relevant readable code, absent means no release identified after that search, restricted requires permission, broken means link failure, unclear includes uncertain relevance. Record exact revision, archived DOI or immutable release, never a moving branch alone.
- operations is one distinct transformation configuration per submission, experiment and stage. Combine repeated seeds/strengths within one documented sweep, recording its full range. Split changed backend, implementation or policy. Record policy probability, order and selectable operations. Do not invent constituents of an opaque policy. Count it once and flag unknown internals. Put benchmark version, upstream provenance and author processing in parameters. Distinguish authors' settings from inherited ones.
- For comparable validation/test operations link paired_id to the train operation within the submission. Use a shared experiment label for a many-arm contrast, list additional train IDs and pair evidence in notes, and aggregate agreement conservatively. Do not duplicate operations just to count multiple comparisons. Match requires comparable nominal transformation and confirmed function/backend and relevant settings. Different requires evidence of a difference. Mixed requires both. Missing links or ambiguous defaults give unclear. No analogous operation gives na. Record library, backend and parameter agreement separately in field-specific evidence. A shared library alone is insufficient.
- control means a documented alternate implementation or natural reference for that operation. Record the specific type, label alignment, timing checks and sensitivity analyses as separate evidence fields. Use no only for documented absence within a fully reviewed design. Unresolved evidence stays unclear. These indicators alone cannot establish bias.

## Evidence

One row per field, assertion and channel. Link to the submitting annotation and, for operation evidence, its exact operation. Include a short verbatim excerpt in citation for ER/VC, locator (page/section or immutable file and lines), scope (source URL, materials searched and access limits), date and notes. For absence use the searched sections and terms in place of an invented quote. Preserve conflicting rows. The paper channel includes official supplements. The code channel includes immutable configs, environments and release artifacts. Require paper availability evidence and both channels for tool, version, parameters, match and control on every operation. Add evidence for family, strength, linkage, component settings and any further claims.

|Status|Use|Do not infer|
|---|---|---|
|ER|Explicit statement in paper channel|A default from current docs|
|VC|Implementation traced in an identified code revision|Historical execution from a dependency alone|
|NR|Complete paper search, applicable field omitted|No tool used|
|NA|Structurally inapplicable, give reason|Missing value|
|UV|Ambiguous, conflicting, inaccessible or insufficient evidence|Negative outcome|

For inherited benchmarks record separate field names audited_statement, upstream_statement, citation_link and historical_mapping. An upstream claim is never ER for the audited paper. Log upstream sources separately in scope and locator. Distinguish a documented missing release from inaccessible code. Record revision linkage as exact for an explicitly mapped experiment snapshot, plausible for a related release, unknown when provenance is insufficient, conflict for contradictory materials and na where no code applies. Trace launch command to config, wrapper, backend and lock file. Verify resolved defaults against the exact historical version. A range or unpinned install does not establish an exact version. Code findings remain separate from paper reporting. Flag mismatches and retain both. Do not execute untrusted code. A verified current implementation with uncertain historical linkage remains UV for historical verification.

## Applicable checklist

For each operation list required keys, values, units, distributions, application probability, order, input representation and label mapping in parameters. Write a JSON object when practical. Record per-key evidence and justify non-applicability. Include settings that affect the actual implementation.

|Family|Additional required keys where applicable|
|---|---|
|Pitch, speed, stretch|ratio or cents, sample rate, algorithm, FFT, hop, window, resampler, block, formant and timing compensation|
|Noise and mixing|distribution, variance vs standard deviation, SNR convention, source selection, gain, clipping, dtype and rounding|
|Room, filter, codec|impulse source, wet mix, filter response, codec mode, bitrate and resampling|
|Masking|axis, count, width, placement, fill and feature scale|
|Geometry|angle/scale/size, center, interpolation, antialiasing, padding, fill, expansion, label coordinates|
|Blur, color, compression|kernel, sigma, boundary, channels, range, encoder, quality, chroma subsampling|
|Adversarial|objective, norm, budget, steps, step size, starts, clipping, target policy|
|Generative edit|model revision, conditioning, edit strength, sampler, steps and selection|
|Benchmark or policy|release, severity, split, generator mapping, constituents, probabilities and ordering|

Completeness refers to paper parameters alone. Complete requires all applicable keys explicitly specified, partial some, none zero after complete review, unclear if the checklist or search is unresolved, na only if no keys apply. Record recoverable defaults separately. Add new families to a versioned manual before scoring them. A version-pinned default is recoverable, not explicit.

## Reconciliation

Align operations across locked submissions by paper, experiment, family, stage and configuration before comparing values. Count unmatched operations as detection disagreements. Preserve both IDs and original values in the case rationale. adjudication references both human submissions, disputed field, supporting evidence, reviewer, final resolution and rationale. Reference additional evidence IDs in rationale. Resolve against the frozen manual, keep UV when no defensible decision exists. Create a separate derived consensus view. Never use consensus for reliability.
