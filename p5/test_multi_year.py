import json
import os
import tempfile
import unittest
from pathlib import Path

from multi_year import build, conflicts, signals
from official import isca, pmlr, sources
from test_official import BIB, INDEX, YAML


def card(year=2022):
    return f"""10.21437/Interspeech.{year}
<h4 class="w3-center w3-bold">Show &amp; Tell</h4>
<div class="paper-type-"><a class="w3-text" href="one_interspeech.html"><p>
<span>研究 &amp; Science</span><br><span class="authors">Şefik Wu, Éric Wang</span></p></a></div></html>"""


class Years(unittest.TestCase):
    def test_cards_and_collisions(self):
        x = isca(card(), 2022)[0]
        y = isca(card(2026).replace('type-"', 'type-long"'), 2026)[0]
        self.assertEqual(y["publication_type"], "long")
        self.assertEqual(x["title"], "研究 & Science")
        self.assertIsNone(x["abstract"])
        self.assertNotEqual(x["record_id"], y["record_id"])
        self.assertEqual(signals(x), ["demo"])
        self.assertTrue(conflicts([x, y])[0]["cross_year"])
        with self.assertRaises(ValueError):
            conflicts([x, x])
        with self.assertRaises(ValueError):
            isca(card(), 2026)
        with self.assertRaises(ValueError):
            isca(card().replace("<br>", ""), 2022)

    def test_historical_names(self):
        y = (
            YAML.replace("267", "162")
            .replace("42nd", "39th")
            .replace("    family:", '    prefix: "van der"\n    family:')
        )
        i = INDEX.replace("267", "162")
        b = BIB.replace("2025", "2022").replace("267", "162")
        row = pmlr(y, i, b, 2022)[0]
        self.assertEqual(row["authors"], ["Éric van der 王 Jr."])
        self.assertEqual(
            (row["conference_year"], row["publication_year"]), (2022, 2026)
        )
        self.assertIn("v162", sources(2022)["volume.html"])
        with self.assertRaises(ValueError):
            pmlr(y, i, b, 2023)
        with self.assertRaises(ValueError):
            pmlr(y.replace("162", "306"), i, b, 2022)
        with self.assertRaises(ValueError):
            pmlr(y.replace("prefix:", "particle:"), i, b, 2022)

    def test_missing_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                build(root, root, root / "missing")
            flags = json.loads((root / "missing/status.json").read_bytes())
            self.assertFalse(flags["aggregate_checked"])
            self.assertFalse(flags["complete"])

    @unittest.skipUnless(
        os.getenv("P5_MULTI_RAW") and os.getenv("P5_OFFICIAL_RAW"), "optional archives"
    )
    def test_full_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("one", "two"):
                build(
                    Path(os.environ["P5_MULTI_RAW"]),
                    Path(os.environ["P5_OFFICIAL_RAW"]),
                    root / name,
                )
            for path in (root / "one").iterdir():
                self.assertEqual(
                    path.read_bytes(), (root / "two" / path.name).read_bytes()
                )
            matrix = json.loads((root / "one/coverage.json").read_bytes())
            self.assertEqual(len(matrix), 10)
            self.assertTrue(all(x["count"] == x["unique"] > 0 for x in matrix))
