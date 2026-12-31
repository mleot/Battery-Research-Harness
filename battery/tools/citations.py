"""Resolve only the methods that contributed to the reported output."""

from collections.abc import Iterable
from html import escape

from battery.domain.provenance import AnalysisProvenance, Citation
from battery.tools.research import catalog


def balance_sources(method: str, weights: dict[str, float]) -> tuple[str, ...]:
    """Fixed schedules and single active objectives have no adaptive update."""
    if (
        method in {"gradnorm", "annealing", "relobralo", "pcgrad"}
        and sum(w > 0 for w in weights.values()) > 1
    ):
        return (method,)
    return ()


def citations(*methods: str) -> tuple[Citation, ...]:
    data = catalog()
    by_id = {m.id: m for m in data.methods}
    selected = [by_id[key] for key in dict.fromkeys(methods)]
    return tuple(
        Citation(
            paper_id=p.id,
            title=p.title,
            url=p.url,
            methods=tuple(m.id for m in selected if p.id in m.papers),
        )
        for p in data.papers
        if any(p.id in m.papers for m in selected)
    )


def citation_records(*methods: str) -> list[dict]:
    return [c.model_dump(mode="json") for c in citations(*methods)]


def attributed(provenance: AnalysisProvenance, *methods: str) -> AnalysisProvenance:
    return provenance.model_copy(update={"citations": citations(*methods)})


def references(items: Iterable[Citation]) -> str:
    lines = [f"- [{c.title}]({c.url}) · {c.paper_id} · {', '.join(c.methods)}" for c in items]
    return "\n\n## Research sources\n\n" + "\n".join(lines) + "\n" if lines else ""


def linked_html(page: str, record: dict) -> str:
    links = {}
    for row in record.get("runs", []) + record.get("trials", []):
        for raw in row.get("citations", []):
            c = Citation.model_validate(raw)
            links[c.paper_id] = (
                f'<li><a href="{escape(c.url)}">{escape(c.title)}</a> · {escape(c.paper_id)}</li>'
            )
    if not links:
        return page
    block = (
        "<details><summary>Research sources across trials</summary><ul>"
        + "".join(links.values())
        + "</ul></details>"
    )
    return page.replace("</main>", block + "</main>", 1) if "</main>" in page else page + block
