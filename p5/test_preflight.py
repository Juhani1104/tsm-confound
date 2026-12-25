import itertools
import json
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import batch
import prepare
import sampling as s
from validate import ROOT, SCHEMA


class Audit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.rows = [
            dict(
                paper_id=f"W{i}",
                venue="ICML",
                year="2024",
                domain=d,
                url=f"https://example.org/{i},x",
            )
            for i, d in enumerate(["music", "speech"] + ["vision"] * 500)
        ]
        self.cfg = dict(
            expected=s.digest(s.canonical(self.rows)),
            source="fixture",
            value="a" * 64,
            allocation=dict(music=1, speech=1, vision=2),
        )
        self.job = dict(venue="ICML", year="2024", source_id="S1")

    def test_platform(self):
        p = self.d / "f.csv"
        data = s.canonical(self.rows)
        p.write_bytes(b"\xef\xbb\xbf" + data.replace(b"\n", b"\r\n"))
        self.assertEqual(s.canonical(s.read(p, s.FIELDS)), data)
        p.write_text('{"value":1,"value":2}')
        with self.assertRaises(ValueError):
            s.strict_json(p)

    def test_identity(self):
        self.assertEqual(
            s.doi_key("http://dx.doi.org/10.1234/AB%2FC"), s.doi_key("doi:10.1234/ab/c")
        )
        for x in ["https://EXAMPLE.org:443/0,x/#id", "https://example.org/e\u0301"]:
            self.rows[1]["url"] = x
            with self.assertRaises(ValueError):
                s.canonical(self.rows)

    def test_replay(self):
        m = s.draw(self.rows, **self.cfg)
        self.assertEqual(m["strata"]["vision"]["weight"], 250)
        self.assertEqual(m["purpose"], "synthetic")
        for field in ("weight", "sample", "reserves"):
            edited = json.loads(json.dumps(m))
            b = edited["strata"]["vision"]
            b[field] = 3 if field == "weight" else b[field][::-1]
            with self.assertRaises(ValueError):
                s.verify(self.rows, edited, **self.cfg)
        with self.assertRaises(ValueError):
            s.draw(self.rows, **self.cfg, purpose="formal")
        for value in ("A" * 64, "a" * 63, "a" * 64 + "\n", False):
            with self.assertRaises(ValueError):
                s.draw(self.rows, **(self.cfg | dict(value=value)))

    def test_collision(self):
        with patch.object(s, "digest", return_value=self.cfg["expected"]):
            m = s.draw(self.rows[::-1], **self.cfg)
            self.assertEqual(m["strata"]["vision"]["sample"], ["W10", "W100"])

    def test_tables(self):
        for spec in SCHEMA["tables"].values():
            self.assertTrue(set(spec["key"] + spec["optional"]) <= set(spec["fields"]))
        for k, t in SCHEMA["refs"].items():
            table, col = k.split(".")
            self.assertIn(col, SCHEMA["tables"][table]["fields"])
            self.assertIn(t, SCHEMA["tables"])
        self.assertEqual(
            (ROOT / "templates/plan.csv").read_text().strip().split(","), batch.PLAN
        )
        self.assertEqual(
            (ROOT / "templates/coverage.csv").read_text().strip(),
            "venue,year,official_url,track_rule,official_count,matched,missing,extra,unresolved,reviewer,checked_at,notes",
        )

    def test_fpc(self):
        population = [1, 1, 0, 0, 0]
        means = [statistics.mean(x) for x in itertools.combinations(population, 2)]
        self.assertAlmostEqual(statistics.pvariance(means), 0.09)
        self.assertAlmostEqual((1 - 2 / 5) * statistics.variance(population) / 2, 0.09)

    def page(self, i=1, n=1):
        return dict(
            meta=dict(count=n),
            results=[
                dict(
                    id=f"https://example.org/W{i}",
                    title="X",
                    doi=None,
                    authorships=[],
                    publication_year=2024,
                    primary_location=dict(source=dict(id="S1")),
                )
            ],
        )

    def test_integrity_and_lock(self):
        cache = batch.Cache(self.d / "cache", 0, lambda _: self.page())
        with self.assertRaises(ValueError):
            batch.run([], self.d, cache)
        with batch.exclusive(self.d), self.assertRaises(FileExistsError):
            batch.run([self.job], self.d, cache)
        batch.run([self.job], self.d, cache)
        (self.d / "inventory.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            prepare.start(self.d, self.d / "out")
        p = next(cache.root.glob("*.json"))
        p.with_suffix(".json.part").write_bytes(b"truncated")
        self.assertFalse(batch.run([self.job], self.d, cache))
        for val in (p.read_bytes().replace(b'"X"', b'"Y"'), b"{"):
            p.write_bytes(val)
            self.assertTrue(batch.run([self.job], self.d, cache))
            self.assertFalse(s.strict_json(self.d / "status.json")["complete"])

    @patch.object(batch, "SIZE", 1)
    def test_pages(self):
        for i, last in enumerate(
            (self.page(1, 2), self.page(2, 3), {}, dict(meta=dict(count=2), results=[]))
        ):
            it = iter([self.page(1, 2), last])
            cache = batch.Cache(self.d / str(i), 0, lambda _, it=it: next(it))
            with self.assertRaises((KeyError, ValueError)):
                batch.collect(self.job, cache)

    def test_smoke(self):
        cache = batch.Cache(self.d / "cache", 0, lambda _: self.page())
        self.assertFalse(batch.run([self.job], self.d, cache, smoke=True))
        with self.assertRaises(ValueError):
            prepare.start(self.d, self.d / "out")

    @patch.object(batch.time, "sleep")
    def test_retry(self, sleep):
        it = iter([TimeoutError(), HTTPError("u", 503, "busy", {}, None), self.page()])

        def get(url):
            x = next(it)
            if isinstance(x, Exception):
                raise x
            return x

        batch.Cache(self.d, 0, get).page("u")
        self.assertEqual(sleep.call_count, 3)

    def test_budget(self):
        def get(url):
            raise HTTPError(url, 429, "quota", {"Retry-After": "3600"}, None)

        c = batch.Cache(self.d, 0, get)
        with self.assertRaises(HTTPError):
            c.page("a")
        with self.assertRaisesRegex(ValueError, "paused"):
            c.page("b")
