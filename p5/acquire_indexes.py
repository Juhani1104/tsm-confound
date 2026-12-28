"""Allowlisted HTML capture for visible_indexes. No automatic live execution."""

import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request

from official import check, digest
from reconcile import encode
from visible_indexes import URLS, parse


def capture(root, open_url, wait=time.sleep):
    """Supply an independently approved NoRedirect opener. Never resume partial runs."""
    check(
        not root.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "external path",
    )
    root.mkdir(parents=True)
    with (root / "ledger.jsonl").open("xb") as ledger:
        for i, (name, url) in enumerate(URLS.items()):
            if i:
                wait(3.3)
            start = time.monotonic()
            request = Request(url, headers={"User-Agent": "P5-metadata/1.0"})
            with open_url(request, timeout=45) as f:
                check(
                    f.status == 200
                    and f.geturl() == url
                    and f.headers.get_content_type() == "text/html",
                    "unexpected response",
                )
                data = f.read(8_000_000)
                check(
                    0 < len(data) < 8_000_000
                    and not data.startswith(b"%PDF")
                    and int(f.headers.get("Content-Length", len(data))) == len(data),
                    "size or type",
                )
            page = data.decode("utf-8-sig")
            if name == "home":
                check(
                    all(
                        f'href="{u.removeprefix(url.rstrip("/"))}"' in page
                        for u in URLS.values()
                        if u.startswith(url + "paper")
                    ),
                    "missing listing",
                )
            else:
                parse(name, page)
            (root / name).write_bytes(data)
            ledger.write(
                encode(
                    dict(
                        name=name,
                        url=url,
                        status=200,
                        mime="text/html",
                        utc=datetime.now(UTC).isoformat(),
                        bytes=len(data),
                        sha256=digest(data),
                        seconds=round(time.monotonic() - start, 3),
                    )
                )
            )
            ledger.flush()
