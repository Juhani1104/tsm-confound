"""Deterministic audit draw. Approval and beacon authenticity are external checks."""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit

DOMAINS = ("music", "speech", "vision")
VERSION = "p5-rank-v1"
FIELDS = ["paper_id", "domain", "venue", "year", "url"]
VENUES = "ICML ICLR NeurIPS ISMIR ICASSP Interspeech CVPR ICCV ECCV".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f, strict=True)
        require(rows.fieldnames == fields, f"unexpected header {path}")
        result = list(rows)
        require(
            all(set(r) == set(fields) and None not in r.values() for r in result),
            f"row width {path}",
        )
        return result


def serialize(fields, rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def url_key(url):
    require(
        re.fullmatch(r"https://[^/\s]+/\S+", url) and not any(ord(c) < 32 for c in url),
        "url",
    )
    u = urlsplit(unicodedata.normalize("NFC", url))
    require(
        u.hostname and not u.username and u.password is None and u.port in (None, 443),
        "url authority",
    )
    return (u.hostname, u.path.rstrip("/"), u.query)


def doi_key(value):
    if not value:
        return ""
    v = unicodedata.normalize("NFC", value).casefold()
    if v.startswith(("http://", "https://")):
        u = urlsplit(v)
        require(u.hostname in ("doi.org", "dx.doi.org"), "doi host")
        v = unquote(u.path.lstrip("/"), errors="strict").casefold()
    v = v.removeprefix("doi:").strip()
    require(re.fullmatch(r"10\.[0-9]{4,9}/\S+", v), "doi")
    return v


def strict_json(path):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
        return dict(pairs)

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def canonical(rows):
    ids, urls = set(), set()
    for r in rows:
        require(
            set(r) == set(FIELDS) and all(type(x) is str for x in r.values()), "fields"
        )
        pid = r["paper_id"]
        require(
            re.fullmatch(r"[A-Za-z0-9_.:-]+", pid) and pid not in ids,
            "duplicate/invalid ID",
        )
        require(
            re.fullmatch(r"https://[^/\s]+/\S+", r["url"])
            and url_key(r["url"]) not in urls
            and unicodedata.is_normalized("NFC", r["url"]),
            "duplicate/invalid URL",
        )
        require(
            r["domain"] in DOMAINS
            and r["venue"] in VENUES
            and re.fullmatch("202[2-6]", r["year"]),
            "stratum or edition",
        )
        ids.add(pid)
        urls.add(url_key(r["url"]))
    require({r["domain"] for r in rows} == set(DOMAINS), "missing stratum")
    return serialize(FIELDS, sorted(rows, key=lambda x: x["paper_id"]))


def draw(
    rows, expected, allocation, source, value, purpose="synthetic", provenance=None
):
    h = digest(canonical(rows))
    require(expected == h, "frame hash mismatch")
    require(
        isinstance(source, str) and source.strip() == source and source, "beacon round"
    )
    require(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
        "256-bit hex required",
    )
    require(type(allocation) is dict and set(allocation) == set(DOMAINS), "allocation")
    require(purpose in ("synthetic", "formal"), "purpose")
    if purpose == "formal":
        require(
            isinstance(provenance, dict)
            and set(provenance)
            == {"provider", "chain", "round", "response_sha256", "approval_ref"}
            and all(type(v) is str and v.strip() for v in provenance.values())
            and re.fullmatch("[0-9a-f]{64}", provenance["response_sha256"])
            and source
            == "|".join(provenance[k] for k in ("provider", "chain", "round")),
            "formal provenance",
        )
    else:
        require(provenance is None, "unexpected provenance")
    result = {
        "purpose": purpose,
        "provenance": provenance,
        "algorithm": VERSION,
        "frame_sha256": h,
        "source_round": source,
        "random_hex": value,
        "allocation": allocation,
        "strata": {},
    }
    for d in DOMAINS:
        ids = [r["paper_id"] for r in rows if r["domain"] == d]
        n, total = allocation[d], len(ids)
        require(type(n) is int and 0 < n <= total, "invalid stratum size")
        prefix = f"{VERSION}|{h}|{value}|{d}|"
        ids.sort(key=lambda i: (digest((prefix + i).encode()), i))
        result["strata"][d] = dict(
            N=total, weight=total / n, sample=ids[:n], reserves=ids[n:]
        )
    return result


def verify(rows, manifest, **commitment):
    wanted = draw(rows, **commitment)
    require(
        json.dumps(wanted, sort_keys=True) == json.dumps(manifest, sort_keys=True),
        "manifest mismatch",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["hash", "draw", "verify"])
    p.add_argument("frame", type=Path)
    p.add_argument("--commitment", type=Path)
    p.add_argument("--manifest", type=Path)
    a = p.parse_args()
    data = read(a.frame, FIELDS)
    if a.mode == "hash":
        print(digest(canonical(data)))
    else:
        opts = strict_json(a.commitment)
        require("purpose" in opts, "explicit purpose required")
        if a.mode == "draw":
            out = draw(data, **opts)
            with a.manifest.open("x", encoding="utf8") as f:
                json.dump(out, f, sort_keys=True, indent=2)
        else:
            verify(data, strict_json(a.manifest), **opts)
            print("verified")
