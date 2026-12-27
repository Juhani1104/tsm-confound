"""Replay two official archives from external, immutable snapshot directories."""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from official import VOLUMES, check, digest, snapshots
from reconcile import encode


def signals(row):
    title = row["title"]
    label = row["session"] or ""
    tests = {
        "position": r"^\s*position\s*:",
        "correction_notice": r"^(?:errat(?:um|a)|corrigendum|correction to|retraction|withdrawn)\b",
    }
    tags = [k for k, v in tests.items() if re.search(v, title, re.I)]
    for key, pattern in {
        "keynote": "keynote",
        "challenge": "challenge",
        "demo": r"show\s*(?:and|&)\s*tell|demonstration|\bdemo\b",
        "workshop": "workshop",
        "tutorial": "tutorial",
        "special": "special session",
    }.items():
        if re.search(pattern, label, re.I):
            tags.append(key)
    return tags


def conflicts(rows):
    buckets = defaultdict(list)
    seen = set()
    for row in rows:
        rid = row["record_id"]
        check(rid not in seen, "duplicate global ID")
        seen.add(rid)
        for field in ("official_url", "official_doi", "title_key"):
            key = row[field]
            if key:
                buckets[field, key].append(row)
        compact = row["title_key"].replace(" ", "")
        if compact:
            buckets["compact", compact].append(row)
    groups = []
    for (method, key), items in sorted(buckets.items()):
        if len(items) < 2:
            continue
        if method == "compact" and len({x["title_key"] for x in items}) == 1:
            continue
        groups.append(
            dict(
                method=method,
                value=key,
                ids=sorted(x["record_id"] for x in items),
                different_authors=len({tuple(x["author_keys"]) for x in items}) > 1,
                cross_year=len({x["conference_year"] for x in items}) > 1,
                cross_venue=len({x["venue"] for x in items}) > 1,
            )
        )
    return groups


def summary(rows):
    x = rows[0]
    year = x["conference_year"]
    venue = x["venue"]
    return dict(
        venue=venue,
        year=year,
        count=len(rows),
        unique=len({r["official_id"] for r in rows}),
        views="Citeproc/HTML/BibTeX"
        if venue == "ICML"
        else ("cards/links (single view)" if year in (2022, 2026) else "array/links"),
        fields={
            k: sum(bool(r[k]) for r in rows)
            for k in (
                "title",
                "authors",
                "official_url",
                "abstract",
                "official_doi",
                "pdf_url",
                "pages",
                "session",
                "track",
            )
        },
        publication_types=Counter(r["publication_type"] or "unknown" for r in rows),
        sessions=Counter(r["session"] for r in rows if r["session"]),
        signals=Counter(tag for r in rows for tag in signals(r)),
        date_conflicts=[r["record_id"] for r in rows if r["publication_year"] != year],
        main_track_verified=False,
    )


def build(new, old, out, years=tuple(VOLUMES)):
    check(
        not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "external output required",
    )
    out.mkdir(parents=True)
    status = dict(
        complete=False,
        formal_frame=False,
        main_track_verified=False,
        reconciled=False,
        aggregate_checked=False,
        version="1.1",
    )
    marker = out / "status.json"
    marker.write_bytes(encode(status))
    hashes = {}

    def save(name, data):
        (out / name).write_bytes(data)
        hashes[name] = digest(data)

    try:
        all_rows = []
        matrix = []
        ledger = []
        with (out / "unified.jsonl").open("xb") as stream:
            for year in sorted(years):
                root = old if year == 2025 else new
                entries = list(
                    snapshots(root, year, "" if year == 2025 else f"{year}-")
                )
                for venue in ("ICML", "Interspeech"):
                    rows = sorted(
                        (x for x in entries if x["venue"] == venue),
                        key=lambda x: x["record_id"],
                    )
                    check(rows, "missing edition")
                    matrix.append(summary(rows))
                    ledger.extend(rows[0]["sources"])
                    payload = b"".join(map(encode, rows))
                    save(f"{venue}-{year}.jsonl", payload)
                    stream.write(payload)
                    all_rows.extend(rows)
        hashes["unified.jsonl"] = digest((out / "unified.jsonl").read_bytes())
        save("conflicts.json", encode(conflicts(all_rows)))
        save("coverage.json", encode(matrix))
        save("sources.jsonl", b"".join(map(encode, ledger)))
        save(
            "types.jsonl",
            b"".join(
                encode(
                    dict(
                        id=x["record_id"],
                        kind=x["publication_type"],
                        session=x["session"],
                        signals=signals(x),
                    )
                )
                for x in all_rows
            ),
        )
        save(
            "manifest.json",
            encode(
                dict(outputs=hashes, inputs={x["url"]: x["sha256"] for x in ledger})
            ),
        )
        status.update(
            aggregate_checked=True,
            records=len(all_rows),
            manifest=hashes["manifest.json"],
        )
    except Exception as exc:
        status["error"] = type(exc).__name__
        raise
    finally:
        marker.write_bytes(encode(status))
    print(len(matrix), len(all_rows), status["manifest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("new", "old", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    build(args.new, args.old, args.out)
