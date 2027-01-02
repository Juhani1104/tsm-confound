import json
import os
import tempfile
import unittest
from email.message import Message
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

from acquire_official import download
from official import PMLR, SOURCES, isca, pmlr, record, snapshots
from reconcile import reconcile, run

YAML = """- title: "Über study"
  volume: 267
  URL: https://proceedings.mlr.press/v267/test.html
  container-title: "42nd International Conference on Machine Learning"
  author:
  - given: "Éric"
    family: "王"
    suffix: "Jr."
  editor:
  id: test
  published: 2026-01-01
"""
INDEX = f'<div class="paper"><a href="{PMLR}test.html">abs</a></div></html>'
BIB = "@Proceedings{ICML2025,\n@InProceedings{pmlr-v267-test,"
PAGE = """10.21437/Interspeech.2025
<h4 class="w3-center">Session</h4><a href="abc_interspeech.html"></a>
data: [['Şefik Wu', 'Über study', 'abc_interspeech', '']],
</html>"""


class OfficialTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = dict(zip(SOURCES, [INDEX, PAGE, YAML, BIB], strict=True))
        self.x = isca(PAGE)[0]
        self.e = dict(
            openalex_id="W1",
            title="Uber study",
            authors=["Sefik A. Wu"],
            venue="Interspeech",
            publication_year=2025,
        )

    def fetch(self, req, timeout):
        name = next(k for k, v in SOURCES.items() if v == req.full_url)
        f = BytesIO(self.data[name].encode())
        f.headers = Message()
        f.status = 200
        f.geturl = lambda: req.full_url
        return f

    def test_unicode_and_optional(self):
        row = pmlr(YAML, INDEX, BIB)[0]
        self.assertEqual(row["authors"], ["Éric 王 Jr."])
        self.assertEqual(
            (row["conference_year"], row["publication_year"]), (2025, 2026)
        )
        self.assertIsNone(row["official_doi"])
        self.assertEqual(self.x["authors"], ["Şefik Wu"])
        self.assertEqual(self.x["abstract_status"], "not_supplied")
        self.assertIsNone(self.x["track"])

    def test_bad_index_and_partial(self):
        for page in [
            PAGE[:-8],
            PAGE.replace("abc_interspeech.html", "b_interspeech.html"),
            PAGE.replace("data:", "other:"),
        ]:
            with self.assertRaises(ValueError):
                isca(page)
        with self.assertRaises(ValueError):
            pmlr(YAML + YAML, INDEX, BIB)
        with self.assertRaises(ValueError):
            pmlr(YAML, INDEX, BIB.splitlines()[0])

    def test_snapshot_replay(self):
        wait = Mock()
        raw = self.root / "raw"
        download(raw, self.fetch, wait)
        self.assertEqual(wait.call_count, 3)
        self.assertEqual(list(snapshots(raw)), list(snapshots(raw)))
        (raw / "annual.html").write_text("changed")
        out = self.root / "out"
        with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
            run(raw, self.root, out)
        flags = json.loads((out / "status.json").read_bytes())
        self.assertFalse(flags["complete"] or flags["inventory_checked"])

    def test_access_barrier(self):
        self.data["volume.html"] = "Access denied"
        with self.assertRaises(ValueError):
            download(self.root / "raw", self.fetch, Mock())
        self.assertFalse((self.root / "raw/volume.html").exists())

    def test_preprint(self):
        x = record(
            "ICML",
            "test",
            "Title",
            ["Wu"],
            2025,
            "267",
            identifier="https://doi.org/10.48550/arXiv.123",
        )
        self.assertIsNone(x["official_doi"])
        self.assertEqual(x["preprint_id"], "10.48550/arxiv.123")
        self.x["official_doi"] = "10.1234/abc"
        e = dict(
            self.e,
            official_doi="https://doi.org/10.1234/ABC",
            preprint_id=x["preprint_id"],
        )
        self.assertEqual(reconcile([self.x], [e])["methods"], {"doi": 1})
        with self.assertRaises(ValueError):
            reconcile([self.x], [dict(e, official_doi=x["preprint_id"])])

    def test_links(self):
        def state(**fields):
            return reconcile([self.x], [dict(self.e, **fields)])["links"][0]["state"]

        self.assertEqual(state(), "probable")
        self.assertEqual(state(official_id="abc_interspeech"), "exact")
        self.assertEqual(state(publication_year=2024), "conflicting")
        self.assertEqual(state(authors=["Other"]), "conflicting")
        self.assertEqual(state(title="Else"), "external_only")
        other = dict(self.x, record_id="other", official_id="b", official_url="other")
        self.assertEqual(
            reconcile([self.x, other], [self.e])["states"], {"ambiguous": 1}
        )
        self.assertTrue(
            all(
                x["duplicate_candidate"]
                for x in reconcile([self.x], [self.e, self.e])["links"]
            )
        )
        self.assertEqual(
            reconcile([self.x], [])["official_only"], [self.x["record_id"]]
        )

    @unittest.skipUnless(
        os.getenv("P5_OFFICIAL_RAW") and os.getenv("P5_PROBES"),
        "optional private fixtures",
    )
    def test_private_replay(self):
        for name in ("a", "b"):
            run(
                Path(os.environ["P5_OFFICIAL_RAW"]),
                Path(os.environ["P5_PROBES"]),
                self.root / name,
            )
        for name in ("status.json", "comparison.json", "official.jsonl"):
            self.assertEqual(
                (self.root / "a" / name).read_bytes(),
                (self.root / "b" / name).read_bytes(),
            )
        report = json.loads((self.root / "a/comparison.json").read_bytes())
        self.assertEqual(report["external"], 4)
        self.assertEqual(report["states"], {"exact": 2, "probable": 2})
        self.assertFalse(report["complete"])
