"""Offline crosswalk only. Never augment official rows automatically."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from official import VERSION, check, digest, doi, norm, snapshots


def probes(root):
    import batch

    for venue in ("ICML", "Interspeech"):
        folder = root / ("smoke-" + venue)
        status = json.loads((folder / "status.json").read_bytes())
        check(status["smoke"] is True and status["complete"] is False, "not a probe")
        (f,) = (folder / "cache").glob("*.json")
        obj = json.loads(f.read_bytes())
        check(
            obj.pop("checksum") == batch.checksum(obj)
            and digest(obj["url"].encode()) == f.stem,
            "bad probe",
        )
        for w in obj["data"]["results"]:
            key = doi(w["doi"])
            pre = key.startswith("10.48550/arxiv.")
            yield dict(
                venue=venue,
                conference_year=2025,
                openalex_id=w["id"],
                official_doi=None if pre else key or None,
                preprint_id=key if pre else None,
                official_url=w["primary_location"]["landing_page_url"],
                authors=[a["author"]["display_name"] for a in w["authorships"]],
                title=w["title"],
                publication_year=w["publication_year"],
                source_hash=digest(f.read_bytes()),
            )


def signature(names):
    return [
        tuple((parts[0], parts[-1])) for name in names if (parts := norm(name).split())
    ]


def keys(x):
    key = doi(x.get("official_doi"))
    check(not key.startswith("10.48550/arxiv."), "preprint in official DOI")
    return {
        "official_id": (x.get("venue"), x["official_id"])
        if x.get("official_id")
        else None,
        "doi": key,
        "url": (x.get("official_url") or "").rstrip("/"),
        "title": norm(x["title"]),
    }


def reconcile(rows, external):
    idx = defaultdict(set)
    lookup = {x["record_id"]: x for x in rows}
    check(len(lookup) == len(rows), "duplicate record")
    for rid, x in lookup.items():
        for k, v in keys(x).items():
            if v:
                idx[k, v].add(rid)
    duplicates = [sorted(ids) for ids in idx.values() if len(ids) > 1]
    links = []
    uses = Counter()
    for e in external:
        hits = {k: idx[k, v] for k, v in keys(e).items() if v and (k, v) in idx}
        strong = set().union(*(ids for k, ids in hits.items() if k != "title"))
        ids = strong or hits.get("title", set())
        method = next(iter(hits), None)
        conflicts = []
        state = "external_only"
        if len(ids) > 1:
            state = "ambiguous"
        elif ids:
            x = lookup[next(iter(ids))]
            for k in ("venue", "conference_year", "publication_year", "official_id"):
                if e.get(k) is not None and e[k] != x[k]:
                    conflicts.append(k)
            if (
                doi(e.get("official_doi"))
                and x["official_doi"]
                and doi(e["official_doi"]) != doi(x["official_doi"])
            ):
                conflicts.append("doi")
            if norm(e["title"]) != x["title_key"]:
                conflicts.append("title")
            if not signature(e["authors"]) or signature(e["authors"]) != signature(
                x["authors"]
            ):
                conflicts.append("authors")
            elif [norm(a) for a in e["authors"]] != x["author_keys"]:
                conflicts.append("author_variant")
            if any(c != "author_variant" for c in conflicts):
                state = "conflicting"
            elif strong:
                state = "exact"
            elif (
                e.get("venue") == x["venue"]
                and e.get("publication_year") == x["publication_year"]
            ):
                state = "probable"
            else:
                state = "ambiguous"
        uses.update(ids)
        links.append(
            dict(
                external=e,
                candidates=sorted(ids),
                method=method,
                state=state,
                conflicts=conflicts,
            )
        )
    counts = Counter(l["external"]["openalex_id"] for l in links)
    for link in links:
        link["duplicate_candidate"] = counts[
            link["external"]["openalex_id"]
        ] > 1 or any(uses[i] > 1 for i in link["candidates"])
        link["review"] = bool(
            link["conflicts"] or link["duplicate_candidate"] or link["state"] != "exact"
        )
    return dict(
        version=VERSION,
        complete=False,
        scope="partial external comparison",
        official=len(rows),
        external=len(links),
        states=Counter(x["state"] for x in links),
        methods=Counter(x["method"] or "none" for x in links),
        official_only=sorted(set(lookup) - set(uses)),
        duplicate_groups=duplicates,
        links=links,
        manual_links=sum(x["review"] for x in links),
        abstracts=sum(bool(x["abstract"]) for x in rows),
        tracks=sum(bool(x["track"]) for x in rows),
        unresolved_type=[x["record_id"] for x in rows if not x["publication_type"]],
    )


def encode(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True).encode() + b"\n"


def run(root, probe_root, out):
    check(
        not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "use external storage",
    )
    out.mkdir(parents=True)
    status = out / "status.json"
    flags = dict(
        complete=False,
        smoke=False,
        inventory_checked=False,
        main_track_verified=False,
        reconciled=False,
        formal_frame=False,
        parser=VERSION,
    )
    status.write_bytes(encode(flags))
    try:
        rows = list(snapshots(root))
        report = reconcile(rows, list(probes(probe_root)))
        files = {
            "official.jsonl": b"".join(map(encode, rows)),
            "comparison.json": encode(report),
        }
        for name, data in files.items():
            (out / name).write_bytes(data)
        flags.update(
            inventory_checked=True, hashes={k: digest(v) for k, v in files.items()}
        )
    except Exception as exc:
        flags["error"] = type(exc).__name__
        raise
    finally:
        status.write_bytes(encode(flags))
    print(len(rows), report["states"], report["methods"], len(report["official_only"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "probes", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.raw, args.probes, args.output)
