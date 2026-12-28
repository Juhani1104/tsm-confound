import os
import tempfile
import unittest
from pathlib import Path

from visible_indexes import MAIN, build, parse

LINK = '<li><a href="/virtual/2023/poster/15">A &amp; B</a></li>'
PROGRAM = f"<title>ICLR 2023 Papers</title><noscript><ul>{LINK}</ul></noscript></html>"
BOOK = """
<h1 class="book-title">Advances in Neural Information Processing Systems 38 Main Conference </h1>
<p class="book-meta">NeurIPS 2025</p>
<span class="paper-count">1 papers</span>
<li class="position_paper_track" data-track="position_paper_track">
<div class="paper-content">
<a title="paper title" href="/paper_files/paper/2025/hash/0123456789abcdef0123456789abcdef-Abstract-Position_Paper_Track.html">Test</a>
<span class="paper-authors">A, B</span></div>
<span class="paper-track-badge">Position Paper Track</span></li></html>
"""


class VisibleTests(unittest.TestCase):
    def test_program_identity(self):
        (row,) = parse("i2023", PROGRAM)
        self.assertEqual(row["record_id"], "ICLR:2023:15")
        self.assertEqual(row["title"], "A & B")
        self.assertIsNone(row["track"])

    def test_program_drift(self):
        for item in (LINK, LINK.replace("poster", "oral"), "<li>unknown</li>"):
            with self.assertRaises(ValueError):
                parse("i2023", PROGRAM.replace(LINK, LINK + item))

    def test_position(self):
        (row,) = parse(MAIN, BOOK)
        self.assertEqual(row["track"], "position_paper_track")
        self.assertEqual(row["authors_raw"], "A, B")

    def test_volume_mismatch(self):
        with self.assertRaises(ValueError):
            parse("n2025", BOOK)

    def test_count_and_track(self):
        for old, new in (
            ("1 papers", "2 papers"),
            ("Position Paper Track", "Other"),
            ("/2025/", "/2024/"),
            ("</html>", ""),
        ):
            with self.assertRaises(ValueError):
                parse(MAIN, BOOK.replace(old, new))

    @unittest.skipUnless(os.getenv("P5_INDEX_RAW"), "optional visible indexes")
    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp) / "one", Path(tmp) / "two"
            root = Path(os.environ["P5_INDEX_RAW"])
            result = build(root, one)
            self.assertEqual(
                [s["count"] for s in result.values()],
                [2834, 3540, 4493, 64, 5823, 1095, 1584, 2296, 3827, 5468],
            )
            self.assertEqual(result, build(root, two))
            for path in one.iterdir():
                self.assertEqual(path.read_bytes(), (two / path.name).read_bytes())

    def test_capture_stops_on_redirect(self):
        from unittest.mock import MagicMock

        from acquire_indexes import capture

        opener = MagicMock()
        response = opener.return_value.__enter__.return_value
        response.status = 200
        response.geturl.return_value = "https://example.org/"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                capture(Path(tmp) / "new", opener)
            response.read.assert_not_called()
            opener.assert_called_once()

    @unittest.skipUnless(os.getenv("P5_INDEX_RAW"), "optional visible indexes")
    def test_capture_from_archive(self):
        from email.message import Message
        from io import BytesIO

        from acquire_indexes import capture
        from visible_indexes import URLS

        root = Path(os.environ["P5_INDEX_RAW"])
        names = {url: name for name, url in URLS.items()}

        def opener(request, timeout):
            url = request.full_url
            response = BytesIO((root / names[url]).read_bytes())
            response.headers = Message()
            response.headers["Content-Type"] = "text/html"
            response.status = 200
            response.geturl = lambda: url
            return response

        with tempfile.TemporaryDirectory() as tmp:
            waits = []
            path = Path(tmp)
            capture(path / "raw", opener, waits.append)
            self.assertEqual(waits, [3.3] * 10)
            self.assertEqual(len(build(path / "raw", path / "out")), 10)
