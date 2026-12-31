"""Check the packaged catalog against repository sources and generate reading copies."""

import argparse
import re
from pathlib import Path

from battery.tools.research import ResearchResult, catalog


def unique(values: list[str]) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate reference in {values}")


def validate(data: ResearchResult) -> None:
    papers = {p.id: p.url for p in data.papers}
    resources = {r.id: r.url for r in data.resources}
    unique([x.id for x in (*data.papers, *data.resources, *data.methods)])
    unique([url.lower() for url in (*papers.values(), *resources.values())])
    unique([p.title.casefold() for p in data.papers])
    for key, suffix in {
        "P001": "2609.10341v2",
        "P003": "s41597-026-08948-9",
        "P004": "math14234424",
    }.items():
        if not papers.get(key, "").endswith("/" + suffix):
            raise ValueError(key)
    for kind, items in (("papers", papers), ("resources", resources)):
        if set(items) != {k for m in data.methods for k in getattr(m, kind)}:
            raise ValueError(f"Missing or orphan {kind}")
    required = {
        "particle": "brendel",
        "mixed-current": "brendel",
        "impedance-aging": "P004",
        "inversion": "P001",
        "thermal-aging": "okane",
        "transport-confidence": "conformal",
        "gradnorm": "gradnorm-paper",
        "annealing": "wang",
        "pcgrad": "yu",
        "relobralo": "relobralo-paper",
    }
    for method, paper in required.items():
        if not any(m.id == method and paper in m.papers for m in data.methods):
            raise ValueError(f"Missing {paper} on {method}")
    for m in data.methods:
        unique([*m.papers, *m.resources, *m.evidence])
        for path in [m.implementation, *m.evidence]:
            if (
                not path.startswith(("battery/", "benchmarks/", "docs/evidence/"))
                or ".." in Path(path).parts
                or not Path(path).is_file()
            ):
                raise ValueError(path)
    for url in resources.values():
        if url.startswith("docs/") and not Path(url).is_file():
            raise ValueError(url)
    for path in Path("docs").rglob("*.md"):
        if path.name == "research-index.md":
            continue
        for publisher in re.findall(
            r"https://www\.(?:mdpi\.com|nature\.com)/[^)\s]+", path.read_text()
        ):
            if publisher not in (
                "https://www.mdpi.com/2227-7390/14/23/4424",
                "https://www.nature.com/articles/s41597-026-08948-9",
            ):
                raise ValueError(publisher)
        for link in re.findall(r"https://(?:doi.org/|arxiv.org/abs/)[^)\s]+", path.read_text()):
            if link.lower() not in {x.lower() for x in (*papers.values(), *resources.values())}:
                raise ValueError(link)


def exports(data: ResearchResult) -> dict[Path, str]:
    lines = [
        "# Research index",
        "[How to cite and coverage audit](research.md) · [BibTeX](research.bib)",
        "## Papers",
    ]
    bib = []
    for p in data.papers:
        methods = " · ".join(f"[{m.id}](#{m.id})" for m in data.methods if p.id in m.papers)
        lines.append(
            f"**[{p.id} · {p.title}]({p.url})** ({p.year})  \n{' / '.join(p.authors)}  \n{methods}"
        )
        bib.append(
            f"@misc{{{p.id},\n  title = {{{{{p.title}}}}},\n  author = {{{' and '.join(p.authors)}}},\n  year = {{{p.year}}},\n  url = {{{p.url}}}\n}}"
        )
    lines.append("## Methods")
    for m in data.methods:
        links = " · ".join(f"[{p.id}]({p.url})" for p in data.papers if p.id in m.papers)
        sources = " · ".join(
            f"[{r.kind} · {r.title}]({'' if r.url.startswith('https:') else '../'}{r.url})"
            for r in data.resources
            if r.id in m.resources
        )
        paths = " · ".join(f"[{p}](../{p})" for p in (m.implementation, *m.evidence))
        lines.extend([f"### {m.id}", f"**{m.relationship}** {links}", m.difference, sources, paths])
    return {
        Path("docs/research-index.md"): "\n\n".join(filter(bool, lines)) + "\n",
        Path("docs/research.bib"): "\n\n".join(bib) + "\n",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    validate(catalog())
    for path, content in exports(catalog()).items():
        if parser.parse_args().write:
            path.write_text(content)
        elif path.read_text() != content:
            raise SystemExit(f"Stale {path}")
