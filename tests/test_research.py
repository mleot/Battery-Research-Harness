import unittest
from importlib.util import find_spec

from pydantic import ValidationError

from battery.tools.research import Paper, research
from scripts.research_index import exports, validate


class ResearchTests(unittest.TestCase):
    def test_offline_contract(self) -> None:
        data = research()
        validate(data)
        for path, body in exports(data).items():
            self.assertEqual(path.read_text(), body)
        self.assertEqual([m.id for m in research("brendel").methods], ["particle", "mixed-current"])
        self.assertEqual(research("P002").status, "unknown_id")
        with self.assertRaises(ValidationError):
            research(" ")
        for papers in (data.papers[1:], data.papers + data.papers[:1]):
            with self.assertRaises(ValueError):
                validate(data.model_copy(update={"papers": papers}))
        with self.assertRaises(ValidationError):
            Paper(**(data.papers[0].model_dump() | {"url": "https://doi.org/missing"}))

    @unittest.skipUnless(
        find_spec("fastapi") and find_spec("pybamm") and find_spec("httpx"), "API extra"
    )
    def test_api(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app

        client = TestClient(app)
        for key in (None, "P004", "particle", "missing"):
            response = client.get("/v1/research", params={"id": key} if key else {})
            self.assertEqual(response.json(), research(key).model_dump(mode="json"))
        self.assertEqual(client.get("/v1/research", params={"id": " "}).status_code, 422)

    def test_only_active_sources(self) -> None:
        from datetime import UTC, datetime

        from battery.domain.provenance import AnalysisProvenance, canonical_config_sha256
        from battery.tools.citations import balance_sources, citations

        for name in ("gradnorm", "annealing", "pcgrad", "relobralo"):
            self.assertFalse(balance_sources(name, {"pde": 0, "data": 1}))
            self.assertEqual(balance_sources(name, {"pde": 1, "data": 1}), (name,))
        for name in ("fixed", "curriculum"):
            self.assertFalse(balance_sources(name, {"pde": 1, "data": 1}))
        digest = canonical_config_sha256({})
        old = AnalysisProvenance(
            analysis_id="a",
            method_name="b",
            method_version="1",
            code_revision="c",
            resolved_config={},
            resolved_config_sha256=digest,
            environment_sha256=digest,
            executed_at=datetime.now(UTC),
        )
        self.assertFalse(old.citations)
        from battery.tools.citations import attributed

        updated = attributed(old, "mixed-current", "gradnorm")
        self.assertEqual(updated.resolved_config_sha256, digest)
        self.assertEqual(
            [c.paper_id for c in updated.citations], ["brendel", "chen", "gradnorm-paper"]
        )
        self.assertEqual(citations("particle", "particle"), citations("particle"))
