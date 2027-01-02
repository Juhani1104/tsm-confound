# P5 · Perturbation implementation and reporting audit

The [stages 2–6 amendment](PREREGISTRATION_AMENDMENT.md) specifies the
specialist-only Tier 2 inventories and the quicknet round fixed by the
amendment merge time. Record and verify that round before downstream
draws. The completed ICASSP Other audit retains its original registration.

The [protocol](PROTOCOL.md) and [randomization registration](PREREGISTRATION.json)
govern the revised design. The older beacon-based instructions and tools below
do not implement this registration. Keep [exploratory work](related_work.md) separate.

## Revised inventory status · 2026-12-30

Phases 2–3 reconciled 34,289 source records across 16 editions, including
11,819 from 2022 and 22,470 from 2025. These counts precede eligibility
screening. The updated CVPR 2025 capture replaced the truncated copy.
The two ICASSP tables of contents supplied 5,166 entries. Earlier viewer
fragments contributed no additional rows.

The ledger uses the ICLR 2022 program and ICLR 2025 proceedings. All 3,703
proceedings titles matched the 2025 program after normalization. The 124
program-only entries remain separate. The ISMIR 2025 listing contained
99 papers. NeurIPS counts cover the main track only.

Phase 4 produced provisional ICASSP labels from titles and, where available
for ambiguous cases, public abstract excerpts. Session headings were absent
in 2025 and were not used for either year.

| Year | Speech | Music | Other | Unresolved | Total |
|---|---:|---:|---:|---:|---:|
| 2022 | 551 | 56 | 1,203 | 55 | 1,865 |
| 2025 | 570 | 82 | 2,592 | 57 | 3,301 |
| Total | 1,121 | 138 | 3,795 | 112 | 5,166 |

### Human review progress

| Queue | Completed | Remaining |
|---|---:|---:|
| A · Music | 138/138 (100%) | 0 |
| B · Unresolved | 112/112 (100%) | 0 |
| **Overall** | **250/250 (100%)** | **0** |

Queue A is complete. The reviewer confirmed Music for all 138 candidates.
Queue B is complete. The reviewer approved 7 Music, 69 Speech, and 36 Other decisions.
Across both queues, the approved totals are 145 Music, 69 Speech, and 36 Other.
The table above this section retains the original AI classifications.

### ICASSP Other audit preregistration · 2027-01-02

The pre-audit inventory contained 145 Music, 1,190 Speech and 3,831 Other
records. The frozen Other population combines 3,795 original Other records
with 36 from Queue B. The registration commits to its exact JSONL bytes.
Source captures, per-paper records and review queues remain private.

After PR #26 merged into main, the first 200 indices of the registered
permutation with stream (1, 0, 0) selected 200 unique records without
replacement. This audit is separate from the pilot and formal samples.

### Completed ICASSP Other audit · 2027-01-02

The human reviewer approved all 200 decisions. Four records changed from
Other to Speech (4/200, 2%), including one tentative decision. The remaining
196 stayed Other (98%). The observed missed-Music proportion was 0/200 (0%).
This does not rule out missed Music papers in the unaudited population.

Review relied primarily on titles and available abstracts. The packet
contained 176 abstracts and flagged 24 gaps. No full-text verification
is claimed.

| Classification | Before audit | After audit |
|---|---:|---:|
| Music | 145 | 145 |
| Speech | 1,190 | 1,194 |
| Other | 3,831 | 3,827 |
| **Total** | **5,166** | **5,166** |

## Runbook

For offline official metadata staging and partial probe reconciliation, see [OFFICIAL.md](OFFICIAL.md). Keep this separate from the CSV sampling workflow.

Python 3.12 recommended, standard library with optional certifi for trusted CA roots. Never disable TLS verification. Run in PowerShell from the repository root. Replace python with the local interpreter if needed. Use an access-controlled workspace outside cloud sync and version control for real data. The ignored local/ directory is for disposable tests only. Keep tokens, identifying keys, raw quotes and full text private. Treat downloaded CSV fields as untrusted text, disable spreadsheet formula interpretation.

```powershell
Set-Location p5
python -m unittest -v
$work = Join-Path $env:LOCALAPPDATA 'P5-audit-v01'
python batch.py discover "$work/discovery"
```

The last command is a dry run. No network or output directory without --execute. Commands below are for authorized later work only. Stop on nonzero exit and inspect diagnostics before proceeding.

### Discover and review

```powershell
python batch.py discover "$work/discovery" --execute
Get-Content "$work/discovery/discovery_failures.json"
Import-Csv "$work/discovery/sources.csv" | Format-Table
```

Discovery searches up to ten source names per venue and initializes a 40-row plan once. Independently match each source to the exact conference and year. Enter only reviewed S IDs in discovery/plan.csv. Duplicate a row for multiple legitimate source IDs. Never use the top hit automatically. If matches are absent or ambiguous, record the gap, use a separate reviewed subset plan and supplement from authorized official metadata. The full grid remains mandatory for coverage. No adapter for automatic publisher or PDF harvesting is included.

### Bounded check before staging

After reviewing sources, make a separate smoke.csv with the plan header and at most two jobs. Run python batch.py smoke FOLDER --plan PATH first, then add --execute after approval. It reads only page one with up to two results per job. Use a fresh folder. Check failures.json and validate the inventory. Smoke status intentionally has complete=false and cannot initialize screening. Do not mix cache formats across software revisions. A stale .writer.lock after a hard crash requires verifying that no writer remains and starting a fresh directory or recovering the lock under supervision. Cache checksums detect accidental changes only. Review handoff checks output hashes. Never infer census completeness from page counts or operational success.

### Stage candidate metadata

```powershell
$plan = "$work/discovery/plan.csv"
python batch.py collect "$work/stage" --plan $plan
python batch.py collect "$work/stage" --plan $plan --execute --workers 1 --delay 2
Get-Content "$work/stage/status.json"
Get-Content "$work/stage/failures.json"
python validate.py "$work/stage"
```

One writer per directory. Inspect the job count before execution. The shared limiter spaces starts by at least two seconds, with 1–4 workers. Retries use bounded exponential backoff and Retry-After. Long throttling or repeated 429 pauses new network calls. Wait for quota recovery. Standard output reports venue, year, source, page, accumulated and expected counts. Each successfully decoded page is an atomic URL-keyed checkpoint. An interrupted snapshot remains incomplete. Rerun the identical command to rebuild from cached pages and fetch missing pages. Completed output is regenerated deterministically from the cache. Use a new snapshot for a revised plan, damaged or inconsistent cache, changed provider data or changed parser. Keep prior snapshots for audit. An interrupted run may have stale failure details. A complete status covers planned requests only. Review errors and counts, including zero jobs and page caps, before staging.

### Reconcile and screen

```powershell
python prepare.py "$work/review" --from-snapshot "$work/stage"
```

Creates a new directory once. Resume by editing that review copy. Never edit stage outputs. Fill coverage.csv and maintain a separate publication crosswalk per edition. Supplement missing records, adjust year to publication edition, establish track, update screening and dedup rows for every added ID, and review all candidate pairs. Recheck normalized titles, authors and DOIs after supplements. CSV definitions live in schema.json and templates/. Missing optional tables are treated as empty for early phases. The plan and coverage helper headers are validated by batch.jobs and validate.check_coverage. Preliminary screening rows intentionally require completion before frame validation.

Only after eligibility review and reconciliation, generate a candidate frame once in a versioned review folder. The following does not select papers.

```powershell
python prepare.py "$work/review"
python validate.py "$work/review" --phase coverage
python sampling.py hash "$work/review/frame.csv"
```

The frame phase checks eligibility and deduplication. The coverage phase additionally checks the approved grid and counts. Neither verifies source authenticity or item-level correspondence. Archive the hashes and review record separately. Do not freeze on validation failure.

### Later gates

- sampling.py exposes hash, draw and verify. Draw requires separate authorization and a verified public round. Verify with the original independently archived commitment, canonical frame and manifest. See manifest.schema.json and PROTOCOL.md. A successful replay alone cannot prove the round was predesignated.
- After authorized annotation, merge locked submissions in a separate review copy. Run python validate.py FOLDER --phase annotations. This checks structure, evidence channels, distinct human annotators and overall overlap among submitted papers. Check the exact random overlap subset, domain quotas, authentic independence, submission completeness against the draw and content fidelity separately.
- All tests use temporary synthetic records or simulated HTTP responses. No private data, official inventory, random draw or reviewer identity belongs in this directory.
