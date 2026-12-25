"""Validate a directory of CSV tables. Missing optional phase tables are empty."""

import argparse
import json
import re
from datetime import date
from pathlib import Path

from sampling import VENUES, canonical, doi_key, read, require

ROOT = Path(__file__).resolve().parent
SCHEMA = json.loads((ROOT / "schema.json").read_text())
TABLES = SCHEMA["tables"]


def check_coverage(folder, inv):
    fields = (ROOT / "templates/coverage.csv").read_text().strip().split(",")
    expected = {
        (v, str(y))
        for v in VENUES
        for y in range(2022, 2027)
        if not (v == "ICCV" and y % 2 == 0 or v == "ECCV" and y % 2 == 1)
    }
    rows = read(Path(folder) / "coverage.csv", fields)
    require(
        len(rows) == len(expected)
        and {(r["venue"], r["year"]) for r in rows} == expected,
        "missing or repeated edition",
    )
    for r in rows:
        count = sum(
            (i["venue"], i["year"], i["track"]) == (r["venue"], r["year"], "main")
            for i in inv.values()
        )
        require(
            count > 0
            and count == int(r["matched"]) == int(r["official_count"])
            and all(r[k] == "0" for k in ("missing", "extra", "unresolved"))
            and r["official_url"].startswith("https://")
            and r["track_rule"].strip()
            and r["reviewer"].strip(),
            "coverage reconciliation",
        )
        date.fromisoformat(r["checked_at"])


def validate(folder, phase="inventory"):
    db = {}
    for t, spec in TABLES.items():
        path = Path(folder) / (t + ".csv")
        rows = read(path, spec["fields"]) if path.exists() else []
        db[t] = {}
        for i, r in enumerate(rows, 2):
            key = tuple(r[k] for k in spec["key"])
            if len(key) == 1:
                key = key[0]
            require(key not in db[t], f"duplicate {t} {key}")
            db[t][key] = r
            for k, v in r.items():
                msg = f"{t}:{i} {k}"
                if not v and k in spec["optional"]:
                    continue
                require(v.strip() and v == v.strip(), msg)
                require(v in SCHEMA["enums"].get(k, [v]), msg)
                if k.endswith("_id"):
                    require(re.fullmatch("[A-Za-z0-9_.:-]+", v), msg)
                if k.endswith("url"):
                    require(re.fullmatch(r"https://[^/\s]+/\S+", v), msg)
                if k in ("retrieved", "accessed", "submitted"):
                    require(date.fromisoformat(v).isoformat() == v, msg)
    for link, target in SCHEMA["refs"].items():
        t, k = link.split(".")
        for r in db[t].values():
            require(not r[k] or r[k] in db[target], link)
    inv, ded, screen = db["inventory"], db["dedup"], db["screening"]
    require(inv, "empty inventory")
    if phase in ("coverage", "annotations"):
        check_coverage(folder, inv)
        require(
            all(i["track"] != "unresolved" for i in inv.values()), "unresolved track"
        )
    for r in ded.values():
        require(
            ded.get(r["canonical_id"], {}).get("canonical_id") == r["canonical_id"],
            "canonical must map to self",
        )
    eligible = set()
    for i, r in screen.items():
        if r["decision"] == "eligible":
            require(
                r["domain"]
                and inv[i]["track"] == "main"
                and ded[i]["canonical_id"] == i,
                "ineligible frame member",
            )
            eligible.add(i)
    if phase != "inventory" or db["frame"]:
        require(set(inv) == set(ded) == set(screen), "incomplete screening")
        require(
            all(r["decision"] != "unresolved" for r in screen.values()), "unresolved"
        )
        require(
            all(
                "pending" not in (r["reason"], r["reviewer"], r["locator"])
                for r in screen.values()
            ),
            "pending",
        )
        require(set(db["frame"]) == eligible, "frame coverage")
        canonical(list(db["frame"].values()))
        dois = set()
        for i, r in db["frame"].items():
            require(
                r["domain"] == screen[i]["domain"]
                and all(r[k] == inv[i][k] for k in ("year", "venue", "url")),
                "frame metadata",
            )
            doi = doi_key(inv[i]["doi"])
            require(not doi or doi not in dois, "duplicate DOI")
            dois.add(doi)
    ops, ann = db["operations"], db["independent"]
    for i, op in ops.items():
        j = op["paired_id"]
        if j:
            require(
                i != j
                and ops[j]["annotation_id"] == op["annotation_id"]
                and {op["stage"], ops[j]["stage"]}
                in ({"train", "test"}, {"train", "validation"}),
                "invalid pair",
            )
        require(j or op["match"] in ("na", "unclear"), "pair required")
    covered = set()
    for e in db["evidence"].values():
        a, o, status = e["annotation_id"], e["operation_id"], e["status"]
        require(not o or ops[o]["annotation_id"] == a, "wrong operation")
        require(
            status
            in (
                ("ER", "NR", "NA", "UV")
                if e["channel"] == "paper"
                else ("VC", "NA", "UV")
            ),
            "channel",
        )
        if status in ("ER", "VC"):
            require(e["citation"], "missing quote")
        if status == "VC":
            require(db["papers"][a]["revision"], "unversioned code")
        if status in ("UV", "NA", "NR"):
            require(e["notes"], "explain missingness")
        covered.add((a, o, e["field"], e["channel"]))
    for paper in db["papers"].values():
        if paper["linkage"] == "exact":
            require(
                paper["revision"] and paper["code_url"], "missing exact code reference"
            )
    for c in db["adjudication"].values():
        x, y = ann[c["first_id"]], ann[c["second_id"]]
        require(
            x["paper_id"] == y["paper_id"]
            and x["actor"] == y["actor"] == "human"
            and x["annotator_id"] != y["annotator_id"]
            and x["codebook"] == y["codebook"]
            and x["round"] == y["round"]
            and db["evidence"][c["evidence_id"]]["field"] == c["field"]
            and db["evidence"][c["evidence_id"]]["annotation_id"]
            in (c["first_id"], c["second_id"]),
            "invalid adjudication",
        )
    if phase == "annotations":
        require(
            ann
            and set(ann)
            == set(db["papers"])
            == {o["annotation_id"] for o in ops.values()},
            "incomplete annotation",
        )
        for i, op in ops.items():
            for k in ("tool", "version", "parameters", "match", "control"):
                for ch in ("paper", "code"):
                    require(
                        (op["annotation_id"], i, k, ch) in covered,
                        f"missing {i} {k} {ch}",
                    )
        for a in ann:
            require(
                (a, "", "availability", "paper") in covered,
                "missing availability evidence",
            )
        require(
            len({r["codebook"] for r in ann.values()}) == 1
            and len({r["round"] for r in ann.values()}) == 1,
            "mixed submissions",
        )
        humans = {}
        for r in ann.values():
            people = humans.setdefault(r["paper_id"], set())
            if r["actor"] == "human":
                people.add(r["annotator_id"])
        require(
            all(humans.values())
            and sum(len(v) >= 2 for v in humans.values()) * 5 >= len(humans),
            "human coverage",
        )
    return db


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument(
        "--phase",
        choices=["inventory", "frame", "coverage", "annotations"],
        default="inventory",
    )
    args = p.parse_args()
    print({k: len(v) for k, v in validate(args.folder, args.phase).items()})
