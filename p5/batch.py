"""OpenAlex metadata staging only. One writer per private snapshot."""

import argparse
import itertools
import json
import re
import ssl
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sampling import VENUES, digest, doi_key, read, require, serialize, strict_json
from validate import TABLES, validate

NAMES = dict(
    zip(
        VENUES,
        [
            "International Conference on Machine Learning",
            "International Conference on Learning Representations",
            "Neural Information Processing Systems",
            "International Society for Music Information Retrieval Conference",
            "International Conference on Acoustics Speech and Signal Processing",
            "Interspeech",
            "Computer Vision and Pattern Recognition",
            "International Conference on Computer Vision",
            "European Conference on Computer Vision",
        ],
    )
)
PLAN = ["venue", "year", "source_id"]
SIZE = 100


@contextmanager
def exclusive(root):
    lock = root / ".writer.lock"
    with lock.open("x") as f:
        f.write("exclusive")
    try:
        yield
    finally:
        lock.unlink()


def checksum(obj):
    return digest(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def today():
    return datetime.now(UTC).date().isoformat()


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch(url):
    context = ssl.create_default_context()
    try:
        import certifi

        context.load_verify_locations(certifi.where())
    except ImportError:
        pass
    with urlopen(
        Request(url, headers={"User-Agent": "P5-metadata/1.0"}),
        timeout=45,
        context=context,
    ) as f:
        return json.load(f)


class Cache:
    def __init__(self, root, delay=2, get=fetch):
        self.root, self.delay, self.get = root, delay, get
        self.lock, self.next = threading.Lock(), 0
        self.stop = False
        root.mkdir(parents=True, exist_ok=True)

    def page(self, url):
        path = self.root / (digest(url.encode()) + ".json")
        if path.exists():
            obj = strict_json(path)
            saved = obj.pop("checksum", None)
            require(saved == checksum(obj), "corrupt cache")
            require(obj["url"] == url, "cache mismatch")
            return obj["date"], obj["data"]
        for attempt in range(4):
            with self.lock:
                require(not self.stop, "provider paused")
                time.sleep(max(0, self.next - time.monotonic()))
                self.next = time.monotonic() + self.delay
            try:
                body = self.get(url)
                require(
                    type(body.get("results")) is list
                    and type(body["meta"]["count"]) is int,
                    "bad response",
                )
                stamp = today()
                obj = dict(url=url, date=stamp, data=body)
                atomic(path, json.dumps(dict(**obj, checksum=checksum(obj))).encode())
                return stamp, body
            except (URLError, TimeoutError, ConnectionError) as err:
                wait = 2 ** (attempt + 1)
                if isinstance(err, HTTPError):
                    if err.code in (401, 402, 403):
                        self.stop = True
                    if err.code not in (429, 500, 502, 503, 504):
                        raise
                    header = err.headers.get("Retry-After")
                    if header:
                        wait = max(
                            wait,
                            int(header)
                            if header.isdigit()
                            else parsedate_to_datetime(header).timestamp()
                            - time.time(),
                        )
                    if err.code == 429 and (attempt == 3 or wait > 120):
                        self.stop = True
                        raise
                if attempt == 3 or wait > 120:
                    raise
                with self.lock:
                    self.next = max(self.next, time.monotonic() + wait)


def discover(root, cache):
    with exclusive(root):
        return _discover(root, cache)


def _discover(root, cache):
    rows, errors = [], []
    for venue, name in NAMES.items():
        url = "https://api.openalex.org/sources?" + urlencode(
            {"search": name, "per_page": 10, "select": "id,display_name,works_count"}
        )
        try:
            _, data = cache.page(url)
            for r in data["results"]:
                rows.append(
                    dict(
                        venue=venue,
                        source_id=r["id"].split("/")[-1],
                        name=r["display_name"],
                        count=r["works_count"],
                    )
                )
            require(data["results"], "no candidates")
        except Exception as e:
            errors.append([venue, str(e)])
    atomic(
        root / "sources.csv", serialize(["venue", "source_id", "name", "count"], rows)
    )
    atomic(root / "discovery_failures.json", json.dumps(errors).encode())
    plan = root / "plan.csv"
    if not plan.exists():
        grid = [
            dict(venue=v, year=y)
            for v in VENUES
            for y in range(2022, 2027)
            if not (v == "ICCV" and y % 2 == 0 or v == "ECCV" and y % 2 == 1)
        ]
        atomic(plan, serialize(PLAN, grid))
    return errors


def jobs(path):
    rows = read(path, PLAN)
    require(
        rows and len({tuple(r.values()) for r in rows}) == len(rows),
        "empty/duplicate plan",
    )
    used = {}
    for r in rows:
        v, y, s = r.values()
        require(
            v in VENUES
            and re.fullmatch("202[2-6]", y)
            and re.fullmatch("S[1-9][0-9]+", s),
            "invalid job",
        )
        require(used.setdefault((s, y), v) == v, "ambiguous source/year")
    return rows


def collect(job, cache, smoke=False):
    v, y, s = (job[k] for k in PLAN)
    rows, count = {}, None
    for page in itertools.count(1):
        url = "https://api.openalex.org/works?" + urlencode(
            {
                "filter": f"primary_location.source.id:{s},publication_year:{y}",
                "select": "id,title,doi,primary_location,publication_year,authorships",
                "page": page,
                "per_page": 2 if smoke else SIZE,
            }
        )
        stamp, data = cache.page(url)
        meta = data["meta"]
        require(
            meta.get("page", page) == page
            and meta.get("per_page", 2 if smoke else SIZE) == (2 if smoke else SIZE),
            "pagination mismatch",
        )
        if count is None:
            count = data["meta"]["count"]
        require(
            count == data["meta"]["count"] and 0 < count and (smoke or count <= 10000),
            "count drift/zero/page cap",
        )
        require(
            len(data["results"]) == min(2 if smoke else SIZE, count - len(rows)),
            "partial page",
        )
        for w in data["results"]:
            i = w["id"].split("/")[-1]
            loc = w["primary_location"]
            require(
                re.fullmatch("W[0-9]+", i)
                and i not in rows
                and str(w["publication_year"]) == y
                and loc["source"]["id"].split("/")[-1] == s,
                "wrong or repeated record",
            )
            if w["doi"]:
                doi_key(w["doi"])
            authors = " | ".join(
                a["author"]["display_name"] or "unknown" for a in w["authorships"]
            )
            rows[i] = dict(
                record_id=i,
                venue=v,
                year=y,
                track="unresolved",
                title=(w["title"] or "[unresolved]").strip(),
                authors=authors or "[unknown]",
                doi=(w["doi"] or "").lower().removeprefix("https://doi.org/"),
                url=w["id"],
                pdf_url=loc.get("pdf_url")
                if (loc.get("pdf_url") or "").startswith("https://")
                else "",
                source_url=url,
                retrieved=stamp,
            )
        print(v, y, s, page, len(rows), count, flush=True)
        if smoke or len(rows) == count:
            return rows


def candidates(rows):
    groups, pairs = {}, {}
    for i, r in sorted(rows.items()):
        title = unicodedata.normalize("NFKC", r["title"]).casefold()
        for k, value in (
            ("doi", doi_key(r["doi"])),
            ("title", re.sub(r"[\W_]+", "", title)),
        ):
            if value and not (k == "title" and title == "[unresolved]"):
                groups.setdefault((k, value), []).append(i)
    for (kind, _), ids in groups.items():
        for a, b in itertools.combinations(ids, 2):
            pairs.setdefault((a, b), dict(left_id=a, right_id=b, method=kind))
    return list(pairs.values())


def run(plan, root, cache, workers=1, smoke=False):
    require(plan and (not smoke or len(plan) <= 2), "empty or oversized smoke plan")
    with exclusive(root):
        return _run(plan, root, cache, workers, smoke)


def _run(plan, root, cache, workers, smoke):
    rows, errors = {}, []
    key = digest(bytes([smoke]) + serialize(PLAN, plan))
    marker = root / "plan.sha256"
    require(
        not marker.exists() or marker.read_text() == key,
        "use fresh snapshot for changed plan",
    )
    atomic(marker, key.encode())
    atomic(root / "status.json", b'{"complete":false}')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [(j, pool.submit(collect, j, cache, smoke)) for j in plan]
        for j, f in tasks:
            try:
                part = f.result()
                require(rows.keys().isdisjoint(part), "overlapping jobs")
                rows.update(part)
            except Exception as e:
                errors.append(dict(job=j, error=type(e).__name__, message=str(e)))
            atomic(root / "failures.json", json.dumps(errors, indent=2).encode())
    for table, data in [
        ("inventory", [rows[k] for k in sorted(rows)]),
        ("candidates", candidates(rows)),
    ]:
        atomic(root / (table + ".csv"), serialize(TABLES[table]["fields"], data))
    if rows:
        validate(root)
    atomic(
        root / "status.json",
        json.dumps(
            dict(
                complete=bool(rows) and not errors and not smoke,
                smoke=smoke,
                scope="planned metadata only",
                records=len(rows),
                hashes={
                    f: digest((root / f).read_bytes())
                    for f in ("inventory.csv", "candidates.csv", "plan.sha256")
                },
            )
        ).encode(),
    )
    return errors


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["discover", "collect", "smoke"])
    p.add_argument("folder", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--delay", type=float, default=2)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    require(2 <= a.delay <= 300, "delay range 2..300")
    todo = jobs(a.plan) if a.action != "discover" else list(NAMES)
    print("jobs", len(todo), "execute", a.execute)
    if a.execute:
        require(
            not (a.folder / "screening.csv").exists(), "review folder cannot be a cache"
        )
        store = Cache(a.folder / "cache", a.delay)
        errors = (
            discover(a.folder, store)
            if a.action == "discover"
            else run(todo, a.folder, store, a.workers, a.action == "smoke")
        )
        raise SystemExit(int(bool(errors)))
