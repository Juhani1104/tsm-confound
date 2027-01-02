"""Phase 4.2 visible HTML indexes only. No eligibility or publication joins."""

import argparse
import html
import json
import re
from collections import Counter
from pathlib import Path

from official import check, digest, norm
from reconcile import encode

HOME = "https://proceedings.neurips.cc/"
ICLR = "https://iclr.cc"
# Preserve original capture names. The extra 2025 link is Main Conference.
MAIN = "creativecheck"
URLS = {
    "home": HOME,
    **{f"n{y}": f"{HOME}paper_files/paper/{y}" for y in range(2022, 2026)},
    MAIN: HOME + "paper_files/paper/2025/vol38-main-conference",
    **{f"i{y}": f"{ICLR}/virtual/{y}/papers.html" for y in range(2022, 2027)},
}


def iclr(page, year):
    check(f"<title>ICLR {year} Papers</title>" in page, "ICLR edition")
    blocks = re.findall(r"<noscript[^>]*>.*?<ul>(.*?)</ul>\s*</noscript>", page, re.S)
    check(len(blocks) == 1, "program list")
    pattern = rf'<li><a href="(/virtual/{year}/poster/([0-9]+))">([^<]+)</a></li>'
    check(not re.sub(pattern, "", blocks[0]).strip(), "unknown program item")
    for path, slug, title in re.findall(pattern, blocks[0]):
        yield dict(
            official_id=slug,
            title=html.unescape(title),
            official_url=ICLR + path,
            route="poster",
            track=None,
            authors=None,
            id_basis="program",
        )


ITEM = re.compile(
    r'<li class="(\w+)" data-track="\1">\s*<div class="paper-content">\s*'
    r'<a title="paper title" href="(/paper_files/paper/(\d+)/hash/'
    r'([a-f0-9]{32})-Abstract-(\w+)\.html)">([^<]+)</a>\s*'
    r'<span class="paper-authors">([^<]+)</span>\s*</div>\s*'
    r'<span class="paper-track-badge">([^<]+)</span>\s*</li>'
)


def neurips(page, year, creative=False):
    label = " Creative AI" if creative else " Main Conference" if year == 2025 else ""
    volume = f"Advances in Neural Information Processing Systems {year - 1987}{label}"
    check(f'<h1 class="book-title">{volume} </h1>' in page, "volume")
    check(f'<p class="book-meta">NeurIPS {year}</p>' in page, "edition")
    items = ITEM.findall(page)
    counts = re.findall(r'class="paper-count">(\d+) papers</span>', page)
    check(counts == [str(len(items))] and len(items) == page.count("/hash/"), "count")
    tracks = {
        "conference": "Main Conference Track",
        "datasets_and_benchmarks"
        + ("_track" if year >= 2024 else ""): "Datasets and Benchmarks Track",
    }
    if year == 2025:
        tracks["position_paper_track"] = "Position Paper Track"
    if creative:
        tracks = {"creative_ai_track": "Creative AI"}
    for track, path, y, slug, suffix, title, authors, badge in items:
        check(y == str(year) and suffix.lower() == track, "permalink")
        check(tracks.get(track) == badge and authors.strip(), "track or authors")
        yield dict(
            official_id=slug,
            official_url=HOME.rstrip("/") + path,
            title=html.unescape(title),
            authors_raw=html.unescape(authors),
            track=track,
            track_label=badge,
            volume=volume,
            id_basis="proceedings_hash",
        )


def parse(name, page):
    check(page.rstrip().endswith("</html>"), "truncated page")
    year = 2025 if name == MAIN else int(name[1:])
    program = name.startswith("i")
    venue = "ICLR" if program else "NeurIPS"
    rows = list(iclr(page, year) if program else neurips(page, year, name == "n2025"))
    check(
        rows and len({r["official_id"] for r in rows}) == len(rows),
        "empty or duplicate",
    )
    for row in rows:
        check(row["title"].strip(), "missing title")
        row.update(
            venue=venue,
            conference_year=year,
            title_key=norm(row["title"]),
            record_id=f"{venue}:{year}:" + row["official_id"],
            publication_type=None,
            verification="index_checked_only",
            parser="visible-html-1",
            source=name,
        )
    return sorted(rows, key=lambda row: row["record_id"])


def build(root, out):
    check(
        not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "external output",
    )
    ledger = (root / "ledger.jsonl").read_bytes()
    entries = [json.loads(line) for line in ledger.splitlines()]
    check([e["name"] for e in entries] == list(URLS), "ledger sequence")
    out.mkdir(parents=True)
    seen = set()
    summary = {}
    for entry in entries:
        name = entry["name"]
        check(
            entry["url"] == URLS[name]
            and entry["status"] == 200
            and entry["mime"] == "text/html"
            and entry["utc"],
            "source",
        )
        data = (root / name).read_bytes()
        check(
            len(data) == entry["bytes"] and digest(data) == entry["sha256"], "snapshot"
        )
        page = data.decode("utf-8-sig")
        if name == "home":
            paths = re.findall(r'href="(/paper_files/paper/202[2-6][^"]*)"', page)
            check(
                sorted(HOME.rstrip("/") + p for p in paths)
                == sorted(u for u in URLS.values() if u.startswith(HOME + "paper")),
                "directory",
            )
            continue
        rows = parse(name, page)
        ids = {r["record_id"] for r in rows}
        check(seen.isdisjoint(ids), "volume overlap")
        seen.update(ids)
        payload = b"".join(encode(r) for r in rows)
        (out / (name + ".jsonl")).write_bytes(payload)
        summary[name] = dict(
            count=len(rows),
            sha256=digest(payload),
            tracks=Counter(r["track"] or "unknown" for r in rows),
            repeated_title_keys=len(rows) - len({r["title_key"] for r in rows}),
        )
    (out / "sources.jsonl").write_bytes(ledger)
    manifest = encode(dict(ledger=digest(ledger), listings=summary))
    (out / "manifest.json").write_bytes(manifest)
    (out / "status.json").write_bytes(
        encode(
            dict(
                manifest=digest(manifest),
                complete=False,
                main_track_verified=False,
                formal_frame=False,
                reconciled=False,
                unsupported=["NeurIPS:2026", "OpenReview"],
            )
        )
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print({k: v["count"] for k, v in build(args.root, args.out).items()})
