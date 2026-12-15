"""Exercise boundaries with valid and invalid imports."""

import unittest
from pathlib import Path

from scripts.check_architecture import check_module


class ArchitectureTests(unittest.TestCase):
    def test_allowed_imports(self) -> None:
        cases = (
            ("domain/dataset.py", "from pydantic import BaseModel"),
            ("data/adapters/parquet.py", "from ..repository import BatteryRepository"),
            ("science/resistance.py", "from ..domain import segment"),
            ("science/resistance.py", "import polars"),
            ("tools/schemas.py", "from ..science.resistance import DCRSpec"),
            ("tools/registry.py", "from .capabilities import ToolCapability"),
            ("tools/handlers.py", "from ..data.repository import BatteryRepository"),
            ("tools/mcp_server.py", "from mcp.server.mcpserver import MCPServer"),
            ("workflows/executor.py", "from ..tools.registry import ToolRegistry"),
        )
        for path, source in cases:
            with self.subTest(path=path, source=source):
                self.assertEqual(check_module(Path(path), source), [])

    def test_disallowed_imports(self) -> None:
        cases = (
            ("domain/dataset.py", "import polars as pl", "domain metadata"),
            ("domain/dataset.py", "from .. import data", "outside the allowed dependencies"),
            ("data/validation.py", "from . import adapters", "independent of storage adapters"),
            ("science/resistance.py", "import battery.data.adapters.parquet as storage", "outside"),
            ("science/resistance.py", "from battery import tools", "outside"),
            (
                "science/resistance.py",
                "if TYPE_CHECKING:\n    from ..data import repository",
                "outside",
            ),
            ("tools/schemas.py", "from .handlers import analyze_dcr", "lower-level tool contract"),
            ("tools/schemas.py", "from .registry import ToolRegistry", "lower-level tool contract"),
            ("tools/__init__.py", "from .handlers import analyze_dcr", "package initialization"),
            ("tools/capabilities.py", "from ..data import repository", "independent of storage"),
            ("tools/handlers.py", "import mcp", "only in battery.tools.mcp_server"),
            (
                "tools/mcp_server.py",
                "from mcp.server.fastmcp import FastMCP",
                "instead of FastMCP",
            ),
            ("tools/mcp_server.py", "import fastmcp", "instead of FastMCP"),
            (
                "workflows/executor.py",
                "from battery.tools import mcp_server",
                "use a tool contract",
            ),
            ("tools/mcp_server.py", "from openai import OpenAI", "outside the battery package"),
            ("__init__.py", "import battery.science", "outside the allowed dependencies"),
            ("utils.py", "", "declare the layer"),
        )
        for path, source, expected in cases:
            with self.subTest(path=path, source=source):
                diagnostics = check_module(Path(path), source)
                self.assertEqual(len(diagnostics), 1)
                self.assertIn(expected, diagnostics[0])

    def test_diagnostic_identifies_file_line_and_import(self) -> None:
        diagnostics = check_module(Path("science/resistance.py"), "\nfrom .. import data")
        self.assertEqual(
            diagnostics,
            [
                "battery/science/resistance.py:2: 'data' is outside the allowed dependencies for science (battery.data)"
            ],
        )
