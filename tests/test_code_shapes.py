"""Representative valid and invalid declarations for each structural rule."""

import unittest
from pathlib import Path
from textwrap import dedent

from scripts.check_architecture import check_module


class CodeShapeTests(unittest.TestCase):
    def test_valid_declarations(self) -> None:
        cases = (
            (
                "science/resistance.py",
                """
                def calculate_dcr(pulses: PulseTable, *, method: DCRSpec) -> DCRTable: ...
                def _dispatch(*args, **kwargs): ...
                """,
            ),
            (
                "tools/handlers.py",
                """
                async def analyze_dcr(request: "DCRRequest", *, repo: BatteryRepository) -> DCRResult:
                    return run(request, repo)
                """,
            ),
            (
                "domain/base.py",
                """
                import pydantic as p

                class DomainModel(p.BaseModel):
                    model_config = p.ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
                """,
            ),
            (
                "science/resistance.py",
                """
                from pydantic import Field

                class DCRSpec(DomainModel):
                    window_s: float = Field(default=1.0, description="Baseline window in seconds.")
                """,
            ),
            ("domain/cell.py", "class FormFactor(StrEnum): ..."),
        )
        for path, source in cases:
            with self.subTest(path=path):
                self.assertEqual(check_module(Path(path), dedent(source)), [])

    def test_invalid_declarations(self) -> None:
        cases = (
            (
                "science/resistance.py",
                "def calculate_dcr(**options: object) -> DCRTable: ...",
                "BR101",
            ),
            (
                "tools/handlers.py",
                "def analyze_dcr(request: DCRRequest, repo: BatteryRepository) -> DCRResult:\n"
                "    return run(request, repo)",
                "BR102",
            ),
            (
                "tools/handlers.py",
                "def analyze_dcr(*, request: DCRRequest) -> DCRResult:\n    return run(request)",
                "BR102",
            ),
            (
                "tools/handlers.py",
                "def analyze_dcr(request: DCRRequest | None = None) -> DCRResult:\n"
                "    return run(request)",
                "BR102",
            ),
            (
                "tools/handlers.py",
                "def analyze_dcr(request: dict[str, object]) -> DCRResult:\n    return run(request)",
                "BR102",
            ),
            (
                "tools/handlers.py",
                "from typing import Mapping as Output\n"
                "def analyze_dcr(request: DCRRequest) -> 'Output[str, float]':\n"
                "    return run(request)",
                "BR103",
            ),
            (
                "tools/handlers.py",
                "def analyze_dcr(request: DCRRequest) -> str:\n    return str(request)",
                "BR103",
            ),
            (
                "tools/handlers.py",
                "def analyze_dcr(request: DCRRequest) -> DCRResult:\n    return empty()",
                "BR304",
            ),
            (
                "domain/cell.py",
                "from pydantic import BaseModel as Model\nclass Cell(Model): ...",
                "BR201",
            ),
            (
                "domain/base.py",
                """
                from pydantic import BaseModel, ConfigDict

                class DomainModel(BaseModel):
                    model_config = ConfigDict(extra="forbid", frozen=False, allow_inf_nan=False)
                """,
                "BR202",
            ),
            (
                "domain/base.py",
                """
                from pydantic import BaseModel, ConfigDict

                class DomainModel(BaseModel):
                    model_config = ConfigDict(
                        extra="forbid", frozen=True, allow_inf_nan=False, **options
                    )
                """,
                "BR202",
            ),
            (
                "tools/schemas.py",
                'class DCRRequest(DomainModel):\n    """Doc."""\n    model_config = ConfigDict(extra=\'allow\')',
                "BR203",
            ),
            (
                "tools/schemas.py",
                'class DCRRequest(DomainModel):\n    """Doc."""\n    timeout_s: float = 5.0',
                "BR301",
            ),
            (
                "tools/schemas.py",
                "from pydantic import Field\n"
                "class CatalogSelection(DomainModel):\n"
                '    """Doc."""\n'
                "    tag: str | None = Field(default=None, description='   ')",
                "BR301",
            ),
            (
                "tools/schemas.py",
                "class UndocumentedResult(DomainModel):\n    pass",
                "BR303",
            ),
            (
                "tools/schemas.py",
                'class PlainSchema:\n    """Doc."""\n    pass',
                "BR303",
            ),
            (
                "tools/mcp_server.py",
                "def wire(server: object) -> None:\n    server.add_tool(fn)",
                "BR302",
            ),
            (
                "science/resistance.py",
                "class DCRSpec(DomainModel):\n    window_s: float = 1.0",
                "BR301",
            ),
        )
        for path, source, rule in cases:
            with self.subTest(path=path, rule=rule, source=source):
                diagnostics = check_module(Path(path), dedent(source))
                self.assertEqual(len(diagnostics), 1)
                self.assertIn(rule, diagnostics[0])

    def test_diagnostic_has_line_and_rule(self) -> None:
        diagnostics = check_module(
            Path("science/resistance.py"), "\n\ndef calculate_dcr(*args): ..."
        )
        self.assertEqual(len(diagnostics), 1)
        self.assertTrue(diagnostics[0].startswith("battery/science/resistance.py:3: BR101:"))
