"""Offline, edition-specific adapters for verified public metadata snapshots."""

import ast
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter

VERSION = "1.0"
VOLUMES = {2022: 162, 2023: 202, 2024: 235, 2025: 267, 2026: 306}
ORDINALS = {2022: "39th", 2023: "40th", 2024: "41st", 2025: "42nd", 2026: "43rd"}


def base(venue, edition):
    check(edition in VOLUMES and venue in ("ICML", "Interspeech"), "unknown edition")
    return (
        f"https://proceedings.mlr.press/v{VOLUMES[edition]}/"
        if venue == "ICML"
        else f"https://www.isca-archive.org/interspeech_{edition}/"
    )


def sources(edition):
    p = base("ICML", edition)
    return {
        "volume.html": p,
        "annual.html": base("Interspeech", edition),
        "citeproc.yaml": p + "assets/bib/citeproc.yaml",
        "bibliography.bib": p + "assets/bib/bibliography.bib",
    }


PMLR = "https://proceedings.mlr.press/v267/"
ISCA = "https://www.isca-archive.org/interspeech_2025/"
SOURCES = {
    "volume.html": PMLR,
    "annual.html": ISCA,
    "citeproc.yaml": PMLR + "assets/bib/citeproc.yaml",
    "bibliography.bib": PMLR + "assets/bib/bibliography.bib",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def norm(s):
    return " ".join(
        re.findall(
            r"[^\W_]+",
            "".join(
                c
                for c in unicodedata.normalize("NFKD", s.casefold())
                if not unicodedata.combining(c)
            ),
        )
    )


def doi(s):
    return re.sub(r"^https?://(?:dx\.)?doi.org/", "", (s or "").strip().lower())


def record(
    venue,
    slug,
    title,
    authors,
    year,
    volume,
    *,
    edition=2025,
    pages=None,
    abstract=None,
    pdf=None,
    session=None,
    identifier=None,
    kind=None,
):
    check(
        re.fullmatch(r"[\w-]+", slug)
        and title.strip()
        and authors
        and all(a.strip() for a in authors),
        "invalid identity",
    )
    key = doi(identifier)
    pre = key.startswith("10.48550/arxiv.")
    return dict(
        record_id=f"{venue}:{edition}:{slug}",
        official_id=slug,
        venue=venue,
        conference_year=edition,
        publication_year=year,
        year_basis="published" if venue == "ICML" else "annual proceedings",
        volume=volume,
        pages=pages,
        title=title,
        title_key=norm(title),
        authors=authors,
        author_keys=[norm(a) for a in authors],
        official_url=base(venue, edition) + slug + ".html",
        official_doi=None if pre else key or None,
        preprint_id=key if pre else None,
        openalex_id=None,
        abstract=abstract or None,
        abstract_status="available" if abstract else "not_supplied",
        pdf_url=pdf,
        session=session,
        publication_type=kind,
        track=None,
        verification="index_checked_only",
    )


def same(rows, ids):
    keys = [x["official_id"] for x in rows]
    check(keys and len(keys) == len(set(keys)), "empty or duplicate publication IDs")
    check(Counter(keys) == Counter(ids), "incomplete or duplicate index")


def pmlr(export, index, bib, edition=2025):
    url = base("ICML", edition)
    volume = str(VOLUMES[edition])
    # Restricted Citeproc dialect. No general YAML object construction.
    check(
        index.rstrip().endswith("</html>") and export.lstrip().startswith("- title: "),
        "unexpected PMLR format",
    )
    rows = []
    for block in export.strip().split("\n- title: "):
        lines = block.removeprefix("- title: ").splitlines()
        fields = {"title": lines[0]}
        for line in lines[1:]:
            m = re.fullmatch(r"  ([\w-]+): *(.*)", line)
            if m:
                k, v = m.groups()
                check(k not in fields, "duplicate field")
                fields[k] = v
            else:
                check(
                    line.startswith(
                        (
                            "  - given:",
                            "    prefix:",
                            "    family:",
                            "    suffix:",
                            "    date-parts:",
                            "      - ",
                        )
                    ),
                    "unexpected Citeproc line",
                )

        def quoted(k, fields=fields):
            value = json.loads(fields.get(k, '""'))
            check(isinstance(value, str), "expected string")
            return value

        parts = block.split("\n  author:", 1)[1].split("\n  editor:", 1)
        check(len(parts) == 2, "author boundary")
        names = parts[0].strip().splitlines()
        authors = []
        while names:
            g = names.pop(0)
            prefix = (
                [names.pop(0)] if names and names[0].startswith("    prefix: ") else []
            )
            f = names.pop(0)
            check(
                g.strip().startswith("- given: ") and f.startswith("    family: "),
                "invalid author",
            )
            parts = [g, *prefix, f]
            if names and names[0].startswith("    suffix: "):
                parts.append(names.pop(0))
            authors.append(
                " ".join(json.loads(x.split(": ", 1)[1]) for x in parts).strip()
            )
        slug = fields["id"]
        check(
            fields["volume"] == volume
            and fields["URL"] == url + slug + ".html"
            and f"{ORDINALS[edition]} International Conference on Machine Learning"
            in quoted("container-title"),
            "wrong PMLR edition",
        )
        rows.append(
            record(
                "ICML",
                slug,
                quoted("title"),
                authors,
                int(fields["published"].split("-")[0]),
                volume,
                edition=edition,
                pages=fields.get("page"),
                abstract=quoted("abstract"),
                pdf=fields.get("PDF"),
                identifier=fields.get("DOI"),
                kind="InProceedings",
            )
        )
    same(
        rows, re.findall('href="' + re.escape(url) + r'([\w-]+)\.html">abs</a>', index)
    )
    check(index.count('class="paper"') == len(rows), "unparsed paper")
    same(
        rows, re.findall(r"^@InProceedings\{pmlr-v" + volume + r"-([\w-]+),", bib, re.M)
    )
    check(
        len(re.findall("^@", bib, re.M)) == len(rows) + 1
        and f"@Proceedings{{ICML{edition}," in bib,
        "unknown BibTeX entry",
    )
    return rows


def isca(page, edition=2025):
    base("Interspeech", edition)
    cards = edition in (2022, 2026)
    check(
        page.rstrip().endswith("</html>")
        and f"10.21437/Interspeech.{edition}" in page
        and page.count("data: [[") == int(not cards),
        "unexpected ISCA index",
    )
    kinds = {}
    if cards:
        data = []
        pattern = r'<div class="paper-type-([^"]*)">\s*<a class="w3-text" href="([\w-]+_interspeech)\.html">\s*<p>\s*<span>(.*?)</span>\s*<br>\s*<span [^>]+>(.*?)</span>'
        for kind, slug, title, authors in re.findall(pattern, page, re.S):
            check("</a>" not in title + authors, "malformed card")
            data.append(
                [html.unescape(authors.strip()), html.unescape(title.strip()), slug, ""]
            )
            kinds[slug] = kind or None
        check(len(data) == page.count('class="paper-type-'), "partial cards")
    else:
        data = ast.literal_eval(page.split("data: ", 1)[1].splitlines()[0].rstrip(", "))
    local = re.findall(r'href="([^/"]+\.html)"', page)
    check(all(x.endswith("_interspeech.html") for x in local), "unknown annual link")
    sessions = {}
    for part in page.split(
        '<h4 class="w3-center w3-bold">' if cards else '<h4 class="w3-center">'
    )[1:]:
        label, body = part.split("</h4>", 1)
        for slug in re.findall(r'href="([\w-]+_interspeech)\.html"', body):
            check(slug not in sessions, "duplicate session ID")
            sessions[slug] = " ".join(html.unescape(label).split())
    rows = []
    for item in data:
        check(
            isinstance(item, list)
            and len(item) == 4
            and all(isinstance(x, str) for x in item),
            "unexpected ISCA row",
        )
        names, title, slug, _ = item
        rows.append(
            record(
                "Interspeech",
                slug,
                title,
                names.split(", "),
                edition,
                f"Interspeech {edition}",
                edition=edition,
                kind=kinds.get(slug),
                session=sessions.get(slug),
            )
        )
    same(rows, list(sessions))
    same(rows, re.findall(r'href="([\w-]+_interspeech)\.html"', page))
    return rows


def snapshots(root, edition=2025, prefix=""):
    ledger = [json.loads(x) for x in (root / "ledger.jsonl").read_text().splitlines()]
    raw = {}
    for name, url in sources(edition).items():
        (entry,) = [x for x in ledger if x["name"] == prefix + name]
        data = (root / (prefix + name)).read_bytes()
        check(
            entry["url"] == url
            and entry["status"] == 200
            and entry["utc"]
            and len(data) == entry["bytes"]
            and digest(data) == entry["sha256"],
            "snapshot mismatch",
        )
        raw[name] = data.decode("utf-8-sig")
    if prefix:
        title = re.search(r"<title>(.*?)</title>", raw["volume.html"], re.S)
        check(
            title
            and f"{ORDINALS[edition]} International Conference on Machine Learning"
            in title[1]
            and str(edition) in title[1]
            and f"Volume {VOLUMES[edition]}" in title[1],
            "incorrect volume title",
        )
    for rows, names in [
        (
            pmlr(
                raw["citeproc.yaml"],
                raw["volume.html"],
                raw["bibliography.bib"],
                edition,
            ),
            ["citeproc.yaml", "volume.html", "bibliography.bib"],
        ),
        (isca(raw["annual.html"], edition), ["annual.html"]),
    ]:
        for row in rows:
            row["sources"] = [
                x for x in ledger if x["name"] in [prefix + n for n in names]
            ]
            row["parser"] = VERSION if edition == 2025 else "1.1"
            yield row
