"""Download and verify the data and the generating code. Standard library only.

usage: python -I src/cn_fetch.py           everything below; safe to rerun, resumes
       python -I src/cn_fetch.py --code    only the official code at the pinned commit

1. CIFAR-10-C.tar from Zenodo record 2535967 (2.9 GB). Downloaded to data/dl/*.part with
   HTTP Range requests, so an interrupted download continues where it stopped. The finished
   file must have the size and the md5 Zenodo lists; otherwise the script stops and keeps
   the file for inspection. Only gaussian_noise.npy and labels.npy are extracted.
2. cifar-10-python.tar.gz from the CIFAR-10 page, checked against the md5 published there.
   Only test_batch and batches.meta are extracted. If p3/data/dl already holds the archive
   (from P3 Phase 1), it is hard-linked instead of downloaded again; the md5 is still checked.
3. hendrycks/robustness cloned and checked out at the pinned commit; the sha256 of
   make_cifar_c.py must match config.json.

Writes data/fetch_record.json: source URLs, download dates (UTC), sizes, expected and actual
md5, and the sha256 of every extracted file. The sha256 values are computed here: they are
not published by anyone and are recorded only so that a later run can check its copy.
"""

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cn_common import C10, C10C, CONFIG, DL, FETCH_RECORD, HERE, OFFICIAL  # noqa: E402

CHUNK = 1 << 22
PIECE = 1 << 18
UA = {"User-Agent": "research-data-fetch/1.0 (python urllib)"}


def now():
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def download(url, dest, size=None, tries=20):
    """Resumable download to dest (via dest.part). Returns the UTC time it finished.

    Reads in 256 KiB pieces, so whatever arrived before a timeout is kept. Gives up only
    after `tries` consecutive attempts that added no byte; an attempt that made progress
    resets the count (a slow server is not a failure).
    """
    if dest.exists():
        return None
    part = dest.with_name(dest.name + ".part")
    fails = 0
    while fails < tries:
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have == size:
            break
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={have}-"})
        got = 0
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:  # server ignored Range: start again
                    have = 0
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    t0, last = time.time(), 0
                    while b := r.read(PIECE):
                        f.write(b)
                        got += len(b)
                        if got - last >= 64 * PIECE:
                            last = got
                            mb = (have + got) / 1e6
                            rate = got / 1e6 / max(time.time() - t0, 1e-9)
                            print(
                                f"  {dest.name}: {mb:.0f} MB, {rate:.2f} MB/s",
                                flush=True,
                            )
            if size is None:
                break
        except Exception as e:  # network error: wait and resume
            fails = 0 if got else fails + 1
            print(f"  {now()} {e!r} after {got} new bytes; failures in a row: {fails}",
                  flush=True)  # fmt: skip
            time.sleep(min(60, 5 * max(fails, 1)))
    if size is not None and part.stat().st_size != size:
        sys.exit(f"{dest.name}: size {part.stat().st_size}, expected {size}")
    part.rename(dest)
    return now()


def check_md5(path, expected):
    got = digest(path, "md5")
    print(f"  md5 {path.name}: expected {expected}, got {got}", flush=True)
    if got != expected:
        sys.exit(f"MD5 MISMATCH for {path.name}: stop and report; file kept at {path}")
    return got


def extract(tgz, members, outdir):
    """Extract the named members only, flat into outdir. Returns {member: sha256}."""
    outdir.mkdir(parents=True, exist_ok=True)
    want, out = set(members), {}
    with tarfile.open(tgz) as tar:
        for m in tar:
            if m.name in want and m.isfile():
                dest = outdir / m.name.split("/")[-1]
                with tar.extractfile(m) as src, open(dest, "wb") as f:
                    shutil.copyfileobj(src, f, CHUNK)
                out[m.name] = digest(dest, "sha256")
                want.discard(m.name)
                if not want:
                    break
    if want:
        sys.exit(f"members not found in {tgz.name}: {sorted(want)}")
    return out


def code():
    c = CONFIG["official_code"]
    if not OFFICIAL.exists():
        OFFICIAL.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", c["repo"], str(OFFICIAL)], check=True)
    subprocess.run(
        ["git", "-C", str(OFFICIAL), "checkout", "-q", c["commit"]], check=True
    )
    sha = digest(OFFICIAL / c["path"], "sha256")
    if sha != c["sha256"]:
        sys.exit(f"{c['path']}: sha256 {sha}, expected {c['sha256']}")
    print(f"official code at {c['commit'][:12]}, {c['path']} sha256 ok", flush=True)
    return {"repo": c["repo"], "commit": c["commit"], "path": c["path"], "sha256": sha}


def main():
    rec = json.load(open(FETCH_RECORD)) if FETCH_RECORD.exists() else {}
    rec["code"] = code()
    DL.mkdir(parents=True, exist_ok=True)

    c = CONFIG["cifar10"]
    tgz = DL / c["file"]
    old = HERE.parent / "data" / "dl" / c["file"]  # P3 Phase 1 copy, if any
    if not tgz.exists() and old.exists():
        os.link(old, tgz)
        rec.setdefault("cifar10", {})["downloaded_utc"] = "hard link to p3/data/dl copy"
    t = download(c["url"], tgz)
    r = rec.setdefault("cifar10", {})
    if t:
        r["downloaded_utc"] = t
    r.update(url=c["url"], file=c["file"], size=tgz.stat().st_size,
             md5_expected=c["md5"], md5_source=c["md5_source"])  # fmt: skip
    r["md5_actual"] = check_md5(tgz, c["md5"])
    r["extracted_sha256"] = extract(tgz, c["members"], C10)

    c = CONFIG["cifar10c"]
    tar = DL / c["file"]
    t = download(c["url"], tar, size=c["size"])
    r = rec.setdefault("cifar10c", {})
    if t:
        r["downloaded_utc"] = t
    r.update(url=c["url"], record=c["record"], doi=c["doi"], file=c["file"],
             size=tar.stat().st_size, md5_expected=c["md5"], md5_source=c["md5_source"])  # fmt: skip
    r["md5_actual"] = check_md5(tar, c["md5"])
    r["extracted_sha256"] = extract(tar, c["members"], C10C)

    rec["checked_utc"] = now()
    json.dump(rec, open(FETCH_RECORD, "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    code() if "--code" in sys.argv else main()
