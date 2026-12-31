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
