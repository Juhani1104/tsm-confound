"""Create a separate review workspace or derive a candidate frame from decisions."""

import argparse
import shutil
from pathlib import Path

from batch import exclusive
from sampling import canonical, digest, require, serialize, strict_json
from validate import ROOT, TABLES, validate


def start(snapshot, folder):
    with exclusive(snapshot):
        _start(snapshot, folder)


def _start(snapshot, folder):
    status = strict_json(snapshot / "status.json")
    require(
        status["complete"] is True and status["smoke"] is False,
        "partial snapshot",
    )
    for f in ("inventory.csv", "candidates.csv", "plan.sha256"):
        require(
            status["hashes"][f] == digest((snapshot / f).read_bytes()),
            "snapshot changed",
        )
    db = validate(snapshot)
    require(len(db["inventory"]) == status["records"] > 0, "snapshot size")
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("inventory", "candidates"):
        shutil.copyfile(snapshot / (name + ".csv"), folder / (name + ".csv"))
    for name in ("screening", "dedup"):
        fields = TABLES[name]["fields"]
        rows = [
            dict(
                record_id=i,
                **(
                    {
                        "decision": "unresolved",
                        "reason": "pending",
                        "reviewer": "pending",
                        "locator": "pending",
                    }
                    if name == "screening"
                    else {}
                ),
            )
            for i in sorted(db["inventory"])
        ]
        (folder / (name + ".csv")).write_bytes(serialize(fields, rows))
    shutil.copyfile(ROOT / "templates" / "coverage.csv", folder / "coverage.csv")


def derive(folder):
    db = validate(folder)
    rows = [
        dict(
            paper_id=i,
            domain=r["domain"],
            **{k: db["inventory"][i][k] for k in ("venue", "year", "url")},
        )
        for i, r in db["screening"].items()
        if r["decision"] == "eligible"
    ]
    data = canonical(rows)
    path = folder / "frame.csv"
    with path.open("xb") as f:
        f.write(data)
    try:
        validate(folder, "frame")
    except Exception:
        path.rename(folder / "invalid_frame.csv")
        raise
    print("Candidate only. Check coverage and exclusions before freeze.", digest(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--from-snapshot", type=Path)
    a = p.parse_args()
    if a.from_snapshot:
        start(a.from_snapshot, a.folder)
    else:
        derive(a.folder)
