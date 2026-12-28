# Official metadata staging v1.1

Run from p5 with Python 3.12. This is a separate offline branch of the workflow.
Never feed these engineering outputs to prepare.py, sampling.py or annotation.
The original v1.0 probe workflow below remains specific to 2025.

## Multi-year replay

From p5, use an immutable Phase 3.5 folder and the Phase 4.1 archive. Verify
the independently retained ledger hashes before running. No network is needed.

```powershell
$env:P5_MULTI_RAW = "$env:LOCALAPPDATA/P5-20261227-phase41"
$env:P5_OFFICIAL_RAW = "$env:LOCALAPPDATA/P5-20261227-phase35"
$env:P5_PROBES = "$env:LOCALAPPDATA/P5-20261227-phase3-probes"
python multi_year.py $env:P5_MULTI_RAW $env:P5_OFFICIAL_RAW "$env:P5_MULTI_RAW/review-$(New-Guid)"
```

The new ledger uses YYYY-prefixed filenames for 2022, 2023, 2024 and 2026.
The 2025 folder retains its unprefixed names and original parser tag. Never
rerun the legacy live command to replay these snapshots. The downloader library
accepts an edition argument for a separately authorized single edition. Its
CLI still targets 2025. The operator must account for cumulative quota across
folders, verify access and mappings, and stop on unexpected formats.

PMLR volumes 162, 202, 235, 267 and 306 use the same checks, with optional
author prefixes before family names. ISCA 2022 and 2026 expose session cards
instead of the 2023–25 search arrays. Check every card against the anchors
and retain nonempty paper-type classes. This is a single representation.
[Interspeech 2026](https://interspeech2026.org/en-AU) reports presentation
totals that differ from archive classes. Keep this edition under review.

Each new build directory contains ten edition files and unified.jsonl sorted
by year, venue and record ID. coverage.json reports field counts, session and
type histograms, year discrepancies and overlapping label signals. types.jsonl
keeps per-ID signals separate from eligibility. conflicts.json flags shared
URLs, article DOIs and normalized or space-stripped titles, with author and
edition differences. This cannot resolve paraphrases or study-level duplicates.
No rows are merged. sources.jsonl lists publication inputs. manifest.json hashes
inputs and derived files, and status.json hashes the manifest. A missing or
invalid input stops aggregation. Discard partial outputs even if some editions
have been written. aggregate_checked confirms index processing only.

## Replay

```powershell
$raw = "$env:LOCALAPPDATA/P5-20261227-phase35"
$probes = "$env:LOCALAPPDATA/P5-20261227-phase3-probes"
$env:P5_OFFICIAL_RAW = $raw
$env:P5_PROBES = $probes
python -m unittest
if ($LASTEXITCODE) { throw 'tests' }
python reconcile.py $raw $probes "$raw/review-$(New-Guid)"
```

The optional test runs only with both variables. Retain independent hashes of ledger.jsonl
and the output manifest. Ledger checks detect file changes but cannot authenticate a
jointly replaced ledger and snapshot. Outputs require a new external folder.
Any exception or missing status invalidates the run. Ignore partial files.

## Sources and boundaries

[Volume 267](https://proceedings.mlr.press/v267/) links
[Citeproc](https://proceedings.mlr.press/v267/assets/bib/citeproc.yaml)
and [BibTeX](https://proceedings.mlr.press/v267/assets/bib/bibliography.bib).
Use the restricted line-oriented Citeproc dialect with JSON strings, ordered
given/family and optional suffix. Compare distinct IDs against every HTML paper
and BibTeX InProceedings key. The Proceedings container is separately checked.
[ISCA](https://www.isca-archive.org/interspeech_2025/) supplies a literal search array
and session anchors. Parse literals without executing JavaScript. The fourth string
is search material, unusable as an abstract. Comma splitting is provisional.
Retain raw strings and author components in the hashed source files. Recheck parser
assumptions before any other year. No correction history or main-track guarantee.

acquire_official.py FOLDER defaults to dry run. Live use requires separate approval,
current robots and terms review, known remaining request and byte budgets, and
an empty external destination. The execute flag requests only four allowlisted
resources sequentially with 3.2 seconds between responses and subsequent requests.
No retries or redirects. The fresh-run ceiling is 100 MB. Count policy requests
and earlier transfers separately and reduce that ceiling before reuse if needed.
Log unsuccessful attempts separately. Stop on failures or access uncertainty.
No publication-page crawling. Preserve the raw files and one JSON ledger entry
per source with name, URL, UTC, status, bytes, seconds, MIME and SHA-256.

## Output contract

- official.jsonl contains one UTF-8 object per entry in source order. record_id
  is venue:conference_year:official_id. official_id is the local slug. venue,
  conference_year, publication_year, year_basis, volume, pages and official_url
  locate the work. ISCA uses the proceedings year with no independent date.
  title and authors preserve display values separately from title_key and
  author_keys (casefolded, decomposed, accents removed, punctuation separated).
  Optional official_doi, preprint_id, openalex_id, session, publication_type,
  track, abstract and pdf_url use null when absent. abstract_status records
  available or not_supplied. verification is index_checked_only. sources holds
  ledger objects and parser identifies the adapter version.
- comparison.json contains version, complete=false, scope, official/external counts,
  states and methods histograms, official_only IDs, duplicate_groups of colliding
  keys, abstracts and tracks counts, unresolved_type IDs and manual_links count.
  Each link retains external metadata and cache hash, candidate IDs, strongest
  method, state (exact, probable, ambiguous, conflicting or external_only),
  conflicts, duplicate_candidate and review. Missing track requires separate
  review across all rows. Official-only means absent from the tested subset.
  ID, normalized DOI and URL outrank title. Incompatible strong keys yield ambiguity.
  Ordered first/last tokens plus venue and year corroborate title matches only
  provisionally. Preprint identifiers never populate official DOI. No automatic joins.
- status.json records output hashes, parser and inventory_checked. complete,
  main_track_verified, reconciled and formal_frame remain false even on success.
  No change to legacy schema.json or templates. A future reviewed mapping must
  retain original IDs and provenance, resolve tracks, reconcile editions and
  establish deduplication before any approved projection to the CSV workflow.

## Next adapter estimates per edition

Reuse the ledger, hashing, status, crosswalk and canonical field concepts.
Extend the venue URL builder, year handling, source list and identity rules
before adding adapters. Estimates exclude policy checks and individual lookups.

|Venue|Preferred listing and adapter|Requests and abstract|Checks and restrictions|
|---|---|---|---|
|ICLR|OpenReview public final venue notes, versioned JSON|ceil(N / allowed page size), often abstract|Check permissions, forum revisions, withdrawals and venue IDs|
|NeurIPS|Annual proceedings HTML hashes|1–3, abstracts often separate|Verify access, mixed tracks and Creative AI separately|
|ISMIR|Conference proceedings and linked archive exports|1–5 if centralized, variable abstracts|Check yearly terms, deposits, DOI granularity and late-breaking tracks|
|ICASSP|IEEE publication-number metadata API|ceil(N / approved page size), deposit dependent|Key and quota approval, remove front matter only after review, compare IEEE and Crossref IDs|
|CVPR|CVF main annual or day HTML|1–5, usually no inline abstract|Check site access, exclude W paths from main mapping, reconcile IEEE DOI|
|ICCV|CVF annual index, same adapter|1–5, usually separate|Check access, day overlap, workshops and IEEE mirrors|
|ECCV|ECVA list plus Springer volume manifests|1 plus number of parts, variable|Check reuse terms, chapter DOI, workshop parts and year drift|

These are planning assumptions. Revalidate availability and permission before automation.

## Phase 4.2 HTML preflight

Keep these partial listings separate from the v1.1 publication schema. Verify the
external ledger against the report before replay. Use a fresh external folder.

~~~powershell
$env:P5_INDEX_RAW = "$env:LOCALAPPDATA/P5-20261228-phase42"
python visible_indexes.py $env:P5_INDEX_RAW "$env:TEMP/index-$(New-Guid)"
~~~

The directory and ten listings are pinned by URL and ledger order. In the capture,
n2025 is Creative AI and creativecheck is the separately linked Main Conference
volume. Use the volume field and sources.jsonl, never infer track from filenames.
NeurIPS rows preserve author display strings, badges, track codes and hash URLs.
ICLR noscript links are program IDs only. The poster route cannot determine
presentation type or acceptance. Do not join these IDs directly to forum IDs.
No OpenReview JSON or NeurIPS 2026 adapter is verified. A missing status invalidates
the build. The manifest binds listing hashes and the source ledger.

For separately approved refreshes after policy and budget checks, acquire_indexes.capture
takes a new external Path and a TLS opener's open method configured with
acquire_official.NoRedirect. No retries. Stop on errors and review format changes.
The live refresh is independent of offline replay.
