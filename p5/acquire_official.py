"""One-shot metadata downloader. Only after independent access review and approval."""

import argparse
import json
import ssl
import time
import urllib.request as http
from datetime import UTC, datetime
from pathlib import Path

from official import SOURCES, check, digest, sources


class NoRedirect(http.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(root, open_url, wait=time.sleep, *, edition=2025):
    prefix = "" if edition == 2025 else f"{edition}-"
    check(
        not root.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "external path required",
    )
    root.mkdir(parents=True)
    remaining = 100_000_000
    with (root / "ledger.jsonl").open("x", encoding="utf8") as ledger:
        for i, (name, url) in enumerate(sources(edition).items()):
            if i:
                wait(3.2)
            start = time.monotonic()
            with open_url(
                http.Request(url, headers={"User-Agent": "P5-metadata/1.0"}), timeout=60
            ) as f:
                mime = f.headers.get_content_type()
                check(
                    f.status == 200
                    and f.geturl() == url
                    and mime
                    in {
                        "text/html",
                        "text/plain",
                        "text/yaml",
                        "application/x-yaml",
                        "application/octet-stream",
                        "application/x-bibtex",
                    },
                    "unexpected response",
                )
                size = int(f.headers.get("Content-Length", 0))
                check(0 <= size < remaining, "budget")
                data = f.read(remaining)
                check(
                    0 < len(data) < remaining
                    and (not size or len(data) == size)
                    and not data.startswith(b"%PDF"),
                    "invalid size or type",
                )
                remaining -= len(data)
                text = data.decode("utf-8-sig")
                marker = {
                    "annual.html": "paper-type-"
                    if edition in (2022, 2026)
                    else "data: [[",
                    "volume.html": 'class="paper"',
                    "citeproc.yaml": "- title: ",
                    "bibliography.bib": f"@Proceedings{{ICML{edition},",
                }[name]
                check(marker in text, "unexpected format or access barrier")
                name = prefix + name
                (root / name).write_bytes(data)
                print(
                    json.dumps(
                        dict(
                            name=name,
                            url=url,
                            status=f.status,
                            utc=datetime.now(UTC).isoformat(),
                            bytes=len(data),
                            sha256=digest(data),
                            seconds=round(time.monotonic() - start, 3),
                            mime=mime,
                        )
                    ),
                    file=ledger,
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        context = ssl.create_default_context()
        try:
            import certifi

            context.load_verify_locations(certifi.where())
        except ImportError:
            pass
        opener = http.build_opener(NoRedirect, http.HTTPSHandler(context=context))
        download(args.folder, opener.open)
    else:
        print("Dry run:", list(SOURCES.values()))
