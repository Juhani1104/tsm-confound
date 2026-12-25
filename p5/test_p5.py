import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import batch
import prepare
from sampling import DOMAINS, canonical, digest, draw, serialize, verify
from validate import ROOT, TABLES, validate


class Tests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.rows = [
            dict(
                paper_id=f"W{n}",
                domain=d,
                venue="ICML",
                year="2025",
                url=f"https://example.org/W{n}",
            )
            for n, d in enumerate(["music"] * 3 + ["speech"] * 5 + ["vision"] * 8)
        ]
        self.opts = dict(
            expected=digest(canonical(self.rows)),
            source="synthetic",
            allocation=dict.fromkeys(DOMAINS, 2),
            value=secrets.token_hex(32),
        )

    def test_replay_weights_and_reserves(self):
        a = draw(self.rows, **self.opts)
        self.assertEqual(a, draw(self.rows[::-1], **self.opts))
        verify(self.rows, json.loads(json.dumps(a)), **self.opts)
        all_ids = []
        for d, w in zip(DOMAINS, [1.5, 2.5, 4]):
            b = a["strata"][d]
            self.assertEqual(len(b["sample"]), 2)
            self.assertEqual(b["weight"], w)
            all_ids.extend(b["sample"] + b["reserves"])
        self.assertCountEqual(all_ids, [r["paper_id"] for r in self.rows])
        a["strata"]["speech"]["reserves"].reverse()
        with self.assertRaises(ValueError):
            verify(self.rows, a, **self.opts)

    def test_invalid(self):
        for rows in ([], self.rows[3:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                canonical(rows)
        for x in ("bad", -1, None):
            with self.assertRaises(ValueError):
                draw(self.rows, **(self.opts | dict(value=x)))
        for x in (0, True, 4, 1.5):
            with self.assertRaises(ValueError):
                draw(
                    self.rows,
                    **(self.opts | dict(allocation=dict.fromkeys(DOMAINS, x))),
                )
        self.rows[0]["year"] = "2024"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            draw(self.rows, **self.opts)

    def test_headers(self):
        for k, s in TABLES.items():
            self.assertEqual(
                (ROOT / "templates" / (k + ".csv")).read_text().strip(),
                ",".join(s["fields"]),
            )

    def write(self, t, rows):
        (self.root / (t + ".csv")).write_bytes(serialize(TABLES[t]["fields"], rows))

    def test_frame_and_unknown(self):
        self.write(
            "inventory",
            [
                dict(
                    record_id=r["paper_id"],
                    venue="ICML",
                    year="2025",
                    url=r["url"],
                    source_url=r["url"],
                    track="main",
                    title="Test",
                    authors="X",
                    retrieved="2026-01-01",
                )
                for r in self.rows
            ],
        )
        self.write(
            "dedup",
            [
                dict(
                    record_id=r["paper_id"],
                    canonical_id=r["paper_id"],
                    reviewer="A",
                    method="unique",
                    rationale="checked",
                )
                for r in self.rows
            ],
        )
        screens = [
            dict(
                record_id=r["paper_id"],
                decision="eligible",
                reason="rotation",
                domain=r["domain"],
                reviewer="A",
                locator="p1",
            )
            for r in self.rows
        ]
        self.write("screening", screens)
        prepare.derive(self.root)
        self.write(
            "independent",
            [
                dict(
                    annotation_id="a",
                    paper_id="W0",
                    annotator_id="A",
                    actor="human",
                    round="1",
                    codebook="v1",
                    submitted="2026-01-01",
                )
            ],
        )
        e = dict(
            evidence_id="e",
            annotation_id="a",
            field="tool",
            channel="paper",
            status="UV",
            locator="p1",
            scope="full",
            accessed="2026-01-01",
            notes="ambiguous",
        )
        self.write("evidence", [e])
        self.assertEqual(validate(self.root)["evidence"]["e"]["status"], "UV")
        self.write("evidence", [e | dict(annotation_id="missing")])
        with self.assertRaisesRegex(ValueError, "evidence.annotation_id"):
            validate(self.root)
        self.write("evidence", [e])
        screens[0]["decision"] = "unresolved"
        self.write("screening", screens)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            validate(self.root)

    @patch.object(batch, "SIZE", 1)
    def test_interrupt_and_resume(self):
        calls = []

        def get(url):
            i = int(parse_qs(urlsplit(url).query)["page"][0])
            calls.append(i)
            if calls == [1, 2]:
                raise KeyboardInterrupt()
            return dict(
                meta=dict(count=2),
                results=[
                    dict(
                        id=f"https://example.org/W{i}",
                        title="Test",
                        doi=None,
                        authorships=[],
                        publication_year=2025,
                        primary_location=dict(source=dict(id="S1")),
                    )
                ],
            )

        cache = batch.Cache(self.root / "cache", 0, get)
        job = [dict(venue="ICML", year="2025", source_id="S1")]
        with self.assertRaises(KeyboardInterrupt):
            batch.run(job, self.root, cache)
        self.assertFalse(
            json.loads((self.root / "status.json").read_bytes())["complete"]
        )
        for _ in range(2):
            self.assertFalse(batch.run(job, self.root, cache))
        self.assertEqual(calls, [1, 2, 2])
        self.assertEqual(len(validate(self.root)["candidates"]), 1)
        prepare.start(self.root, self.root / "review")

    def test_failure_isolation(self):
        def get(url):
            if "S2" in url:
                raise ValueError("synthetic failure")
            return dict(
                meta=dict(count=1),
                results=[
                    dict(
                        id="https://example.org/W1",
                        title="Test",
                        doi=None,
                        authorships=[],
                        publication_year=2025,
                        primary_location=dict(source=dict(id="S1")),
                    )
                ],
            )

        jobs = [dict(venue="ICML", year="2025", source_id=s) for s in ("S2", "S1")]
        errors = batch.run(jobs, self.root, batch.Cache(self.root / "cache", 0, get), 2)
        self.assertEqual(len(errors), 1)
        self.assertIn("W1", validate(self.root)["inventory"])
        with self.assertRaises(ValueError):
            prepare.start(self.root, self.root / "review")

    def test_adjudication_and_coverage_gate(self):
        self.test_frame_and_unknown()
        self.write(
            "screening",
            [
                dict(
                    record_id=r["paper_id"],
                    decision="eligible",
                    reason="rotation",
                    domain=r["domain"],
                    reviewer="A",
                    locator="p1",
                )
                for r in self.rows
            ],
        )
        a = validate(self.root)["independent"]["a"]
        b = a | dict(annotation_id="b", annotator_id="B")
        self.write("independent", [a, b])
        self.write(
            "adjudication",
            [
                dict(
                    case_id="c",
                    first_id="a",
                    second_id="b",
                    field="tool",
                    resolution="UV",
                    rationale="ambiguous",
                    adjudicator="C",
                    evidence_id="e",
                )
            ],
        )
        self.assertIn("c", validate(self.root)["adjudication"])
        (self.root / "coverage.csv").write_bytes(
            (ROOT / "templates/coverage.csv").read_bytes()
        )
        with self.assertRaisesRegex(ValueError, "edition"):
            validate(self.root, "coverage")
        self.write("independent", [a, b | dict(actor="ai_generated")])
        with self.assertRaisesRegex(ValueError, "adjudication"):
            validate(self.root)

    def test_rate_retry(self):
        calls = []

        def get(url):
            calls.append(url)
            if len(calls) == 1:
                raise batch.HTTPError(url, 429, "slow", {"Retry-After": "5"}, None)
            return dict(meta=dict(count=0), results=[])

        with patch.object(batch.time, "sleep") as sleep:
            batch.Cache(self.root, 0, get).page("https://example.org/")
            self.assertGreater(sleep.call_args.args[0], 4)
            self.assertEqual(len(calls), 2)

    def test_discovery_and_full_bundle(self):
        def get(url):
            return dict(
                meta=dict(count=1),
                results=[dict(id="S1", display_name="Test", works_count=1)],
            )

        batch.discover(self.root, batch.Cache(self.root / "cache", 0, get))
        with self.assertRaises(ValueError):
            batch.jobs(self.root / "plan.csv")
        grid = batch.read(self.root / "plan.csv", batch.PLAN)
        self.assertEqual(len(grid), 40)
        inv, coverage, dedup, screens = [], [], [], []
        for n, j in enumerate(grid):
            i = f"W{n}"
            url = f"https://example.org/{n}"
            inv.append(
                dict(
                    record_id=i,
                    venue=j["venue"],
                    year=j["year"],
                    track="main",
                    title=i,
                    authors="Test",
                    url=url,
                    source_url=url,
                    retrieved="2026-01-01",
                )
            )
            coverage.append(
                dict(
                    venue=j["venue"],
                    year=j["year"],
                    official_url=url,
                    track_rule="main",
                    official_count=1,
                    matched=1,
                    missing=0,
                    extra=0,
                    unresolved=0,
                    reviewer="A",
                    checked_at="2026-01-01",
                )
            )
            dedup.append(
                dict(
                    record_id=i,
                    canonical_id=i,
                    method="unique",
                    rationale="checked",
                    reviewer="A",
                )
            )
            screens.append(
                dict(
                    record_id=i,
                    decision="eligible",
                    reason="test",
                    domain=DOMAINS[n % 3],
                    reviewer="A",
                    locator="p1",
                )
            )
        for k, rows in (("inventory", inv), ("dedup", dedup), ("screening", screens)):
            self.write(k, rows)
        fields = (ROOT / "templates/coverage.csv").read_text().strip().split(",")
        (self.root / "coverage.csv").write_bytes(serialize(fields, coverage))
        prepare.derive(self.root)
        self.write(
            "independent",
            [
                dict(
                    annotation_id=a,
                    paper_id="W0",
                    annotator_id=a,
                    actor="human",
                    round="1",
                    codebook="v1",
                    submitted="2026-01-01",
                )
                for a in "AB"
            ],
        )
        self.write(
            "papers",
            [
                dict(annotation_id=a, availability="unclear", linkage="unknown")
                for a in "AB"
            ],
        )
        self.write(
            "operations",
            [
                dict(
                    operation_id=a,
                    annotation_id=a,
                    experiment="x",
                    stage="train",
                    family="noise",
                    transformation="noise",
                    completeness="unclear",
                    match="unclear",
                    control="unclear",
                )
                for a in "AB"
            ],
        )
        evidence = []
        for a in "AB":
            for k in (
                "availability",
                "tool",
                "version",
                "parameters",
                "match",
                "control",
            ):
                for ch in ["paper"] if k == "availability" else ["paper", "code"]:
                    evidence.append(
                        dict(
                            evidence_id=f"e{len(evidence)}",
                            annotation_id=a,
                            operation_id="" if k == "availability" else a,
                            field=k,
                            channel=ch,
                            status="UV",
                            locator="p1",
                            scope="test",
                            accessed="2026-01-01",
                            notes="unknown",
                        )
                    )
        self.write("evidence", evidence)
        self.assertEqual(len(validate(self.root, "annotations")["evidence"]), 22)
