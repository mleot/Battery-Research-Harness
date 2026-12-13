"""Live stdio integration tests for agent discovery, DCR requests, and footguns over MCP."""

import asyncio
import importlib.util
import json
import os
import sys
import unittest
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository
from battery.tools.schemas import (
    DatasetCatalogResult,
    DCRGroupValue,
    DCRResult,
)
from examples.synthetic_cycling import write_synthetic_dataset
from examples.synthetic_database import write_synthetic_database

_MCP_AVAILABLE = importlib.util.find_spec("mcp") is not None
_DEFAULT_BDA_CATALOG = (
    Path(__file__).resolve().parent.parent / "examples" / "generated" / "bda-protocol-catalog"
)


def _resolve_bda_catalog_dir() -> Path | None:
    env_override = os.environ.get("BATTERY_BDA_CATALOG")
    candidate = Path(env_override) if env_override else _DEFAULT_BDA_CATALOG
    if (candidate / "catalog.json").is_file():
        return candidate
    return None


def _extract_tool_payload(result: object) -> Mapping[str, object]:
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, Mapping):
        return structured
    content = getattr(result, "content", ())
    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parsed = json.loads(text)
            if isinstance(parsed, Mapping):
                return parsed
    raise AssertionError(f"Unable to extract JSON payload from MCP tool result: {result!r}")


def _assert_all_schema_fields_documented(
    test_case: unittest.TestCase, schema: Mapping[str, object], *, tool_name: str
) -> None:
    properties = schema.get("properties", {})
    assert isinstance(properties, Mapping)
    for field_name, field_schema in properties.items():
        assert isinstance(field_schema, Mapping)
        test_case.assertTrue(
            field_schema.get("description"),
            f"{tool_name}.{field_name} is missing a schema description",
        )
    defs = schema.get("$defs", {})
    assert isinstance(defs, Mapping)
    for def_name, def_schema in defs.items():
        assert isinstance(def_schema, Mapping)
        def_props = def_schema.get("properties", {})
        assert isinstance(def_props, Mapping)
        for field_name, field_schema in def_props.items():
            assert isinstance(field_schema, Mapping)
            test_case.assertTrue(
                field_schema.get("description"),
                f"{tool_name}.$defs.{def_name}.{field_name} is missing a schema description",
            )


@asynccontextmanager
async def _open_live_mcp_session(
    catalog_dir: Path,
    *,
    artifacts_dir: Path | None = None,
) -> AsyncIterator[tuple[object, object]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-m", "battery.tools.mcp_server", str(catalog_dir)]
    if artifacts_dir is not None:
        args.extend(["--artifacts", str(artifacts_dir)])

    server_params = StdioServerParameters(
        command=sys.executable,
        args=args,
    )
    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        init_result = await session.initialize()
        yield session, init_result


@unittest.skipUnless(_MCP_AVAILABLE, "optional 'mcp' extra is not installed")
class LiveMCPDCRIntegrationTests(unittest.TestCase):
    """End-to-end tests launching battery.tools.mcp_server over real stdio transport."""

    def test_agent_discovery_then_dcr_request_with_artifacts_over_live_stdio(self) -> None:
        async def _run() -> None:
            with TemporaryDirectory() as tmp:
                catalog_dir = Path(tmp) / "pulse"
                artifacts_dir = Path(tmp) / "artifacts"
                dataset = write_synthetic_dataset(catalog_dir)

                async with _open_live_mcp_session(catalog_dir, artifacts_dir=artifacts_dir) as (
                    session,
                    init_result,
                ):
                    # 1. Server instructions & tool discovery: inspect schemas and metadata
                    instructions = getattr(init_result, "instructions", None)
                    self.assertIsInstance(instructions, str)
                    self.assertIn("list_datasets", instructions)
                    self.assertIn("analyze_dcr", instructions)

                    tools_response = await session.list_tools()  # type: ignore[attr-defined]
                    tools_by_name = {tool.name: tool for tool in tools_response.tools}
                    self.assertEqual(list(tools_by_name.keys()), ["list_datasets", "analyze_dcr"])

                    for tool_name, tool in tools_by_name.items():
                        self.assertTrue(tool.description)
                        self.assertFalse(tool.input_schema.get("additionalProperties", True))
                        self.assertIsNotNone(tool.output_schema)
                        _assert_all_schema_fields_documented(
                            self, tool.input_schema, tool_name=tool_name
                        )

                    # list_datasets only exposes catalog-level filters (not trace-only filters)
                    list_defs = tools_by_name["list_datasets"].input_schema.get("$defs", {})
                    self.assertIn("CatalogSelection", list_defs)
                    self.assertNotIn("CycleRange", list_defs)
                    self.assertNotIn("NumericRange", list_defs)

                    dcr_tool = tools_by_name["analyze_dcr"]
                    self.assertIsInstance(dcr_tool.meta, Mapping)
                    accepted_modalities = set(dcr_tool.meta["accepted_modalities"])
                    self.assertEqual(accepted_modalities, {"cycling"})
                    self.assertEqual(
                        dcr_tool.meta["required_columns"],
                        ["test_time_second", "voltage_volt", "current_ampere"],
                    )
                    self.assertGreaterEqual(len(dcr_tool.meta["scientific_requirements"]), 3)

                    # 2. Data discovery: list available datasets without hardcoded IDs
                    catalog_raw = await session.call_tool("list_datasets", {})  # type: ignore[attr-defined]
                    self.assertFalse(catalog_raw.is_error)
                    catalog = DatasetCatalogResult.model_validate(
                        _extract_tool_payload(catalog_raw)
                    )
                    self.assertEqual(catalog.total_count, 1)

                    eligible = [
                        entry
                        for entry in catalog.datasets
                        if entry.dataset.modality in accepted_modalities
                    ]
                    self.assertEqual(len(eligible), 1)
                    discovered_dataset_id = eligible[0].dataset.dataset_id
                    discovered_cell_id = eligible[0].cell_id
                    assert discovered_cell_id is not None

                    # 3. DCR request built directly from discovered dataset_id
                    dcr_raw = await session.call_tool(  # type: ignore[attr-defined]
                        "analyze_dcr",
                        {
                            "selection": {"dataset_ids": [discovered_dataset_id]},
                            "method": {"measurement_times_s": [0.1, 1.0, 10.0]},
                            "group_by": ["cell", "cycle"],
                        },
                    )
                    self.assertFalse(dcr_raw.is_error)
                    result = DCRResult.model_validate(_extract_tool_payload(dcr_raw))

                    self.assertEqual(result.status, "success")
                    self.assertEqual(result.diagnostics, ())
                    self.assertEqual(len(result.summaries), 3)
                    self.assertEqual(result.provenance.tool_name, "analyze_dcr")
                    self.assertEqual(result.provenance.input_datasets, (dataset,))

                    ten_s = result.summaries[2]
                    self.assertEqual(ten_s.measurement_time_s, 10.0)
                    self.assertEqual(ten_s.cells_analyzed, 1)
                    self.assertEqual(ten_s.pulses_analyzed, 1)
                    self.assertEqual(ten_s.pulses_excluded, 0)
                    assert ten_s.median_resistance_ohm is not None
                    self.assertAlmostEqual(ten_s.median_resistance_ohm, 0.044787, places=5)
                    self.assertEqual(
                        ten_s.group_values,
                        (
                            DCRGroupValue(key="cell", value=discovered_cell_id),
                            DCRGroupValue(key="cycle", value=1),
                        ),
                    )

                    self.assertEqual(len(result.artifacts), 1)
                    artifact = result.artifacts[0]
                    self.assertEqual(artifact.schema_version, "dcr_measurements.v1")
                    persisted = pl.read_parquet(artifacts_dir / artifact.uri)
                    self.assertEqual(persisted.height, 3)
                    self.assertIn("resistance_ohm", persisted.columns)

        asyncio.run(_run())

    def test_multi_cell_discovery_and_footguns_over_live_stdio(self) -> None:
        async def _run() -> None:
            with TemporaryDirectory() as tmp:
                catalog_dir = Path(tmp) / "db"
                write_synthetic_database(catalog_dir, cells_per_design=2, aging_cycles=2)
                repo = LocalParquetRepository(catalog_dir)
                expected_df = pl.read_csv(catalog_dir / "expected.csv")

                async with _open_live_mcp_session(catalog_dir) as (session, _):
                    tools_response = await session.list_tools()  # type: ignore[attr-defined]
                    dcr_tool = next(t for t in tools_response.tools if t.name == "analyze_dcr")
                    accepted_modalities = set(dcr_tool.meta["accepted_modalities"])

                    # 1. Discover everything in the catalog first
                    all_raw = await session.call_tool("list_datasets", {})  # type: ignore[attr-defined]
                    self.assertFalse(all_raw.is_error)
                    all_catalog = DatasetCatalogResult.model_validate(
                        _extract_tool_payload(all_raw)
                    )
                    self.assertGreater(all_catalog.total_count, 0)

                    hppc_entries = [
                        entry
                        for entry in all_catalog.datasets
                        if entry.dataset.modality in accepted_modalities
                        and entry.protocol_family == "hppc"
                    ]
                    discovered_designs = sorted(
                        {entry.design_id for entry in hppc_entries if entry.design_id is not None}
                    )
                    self.assertEqual(len(discovered_designs), 3)
                    discovered_cell = hppc_entries[0].cell_id
                    assert discovered_cell is not None

                    # 2. Run DCR request constructed strictly from discovered designs
                    dcr_raw = await session.call_tool(  # type: ignore[attr-defined]
                        "analyze_dcr",
                        {
                            "selection": {
                                "design_ids": discovered_designs,
                                "protocol_family": "hppc",
                            },
                            "method": {"measurement_times_s": [0.1, 1.0, 10.0]},
                            "group_by": ["design"],
                        },
                    )
                    self.assertFalse(dcr_raw.is_error)
                    result = DCRResult.model_validate(_extract_tool_payload(dcr_raw))
                    self.assertEqual(result.status, "success")
                    self.assertEqual(len(result.summaries), 9)

                    for summary in result.summaries:
                        design_id = summary.group_values[0].value
                        assert isinstance(design_id, str)
                        dataset_ids = {
                            d.dataset_id
                            for d in repo.list_datasets(design_id=design_id, protocol_family="hppc")
                        }
                        ref_values = (
                            expected_df.filter(
                                pl.col("dataset_id").is_in(list(dataset_ids))
                                & (pl.col("metric") == "dcr")
                                & (pl.col("measurement_time_s") == summary.measurement_time_s)
                            )
                            .get_column("value")
                            .to_list()
                        )
                        assert summary.median_resistance_ohm is not None
                        self.assertAlmostEqual(
                            summary.median_resistance_ohm, median(ref_values), places=5
                        )

                    # 3. Footgun: passing trace-only filter to list_datasets is rejected
                    bad_catalog_filter = await session.call_tool(  # type: ignore[attr-defined]
                        "list_datasets",
                        {"selection": {"cycle_range": {"minimum": 1, "maximum": 2}}},
                    )
                    self.assertTrue(bad_catalog_filter.is_error)

                    # 4. Footgun: top-level typo (passing method field at top level) is rejected
                    top_level_typo = await session.call_tool(  # type: ignore[attr-defined]
                        "analyze_dcr",
                        {"measurement_times_s": [10.0]},
                    )
                    self.assertTrue(top_level_typo.is_error)

                    # 5. Footgun: unknown nested field, invalid bounds, and duplicate group_by
                    for bad_args in (
                        {"method": {"unknown_field": 123}},
                        {"method": {"measurement_times_s": [-1.0]}},
                        {"group_by": ["cell", "cell"]},
                    ):
                        with self.subTest(bad_args=bad_args):
                            bad_raw = await session.call_tool("analyze_dcr", bad_args)  # type: ignore[attr-defined]
                            self.assertTrue(bad_raw.is_error)

                    # 6. Footgun: mixed modalities (EIS + cycling) & truncated pulse (20 s > 15 s)
                    partial_raw = await session.call_tool(  # type: ignore[attr-defined]
                        "analyze_dcr",
                        {
                            "selection": {"cell_ids": [discovered_cell]},
                            "method": {"measurement_times_s": [1.0, 20.0]},
                            "group_by": ["cell"],
                        },
                    )
                    self.assertFalse(partial_raw.is_error)
                    partial = DCRResult.model_validate(_extract_tool_payload(partial_raw))
                    self.assertEqual(partial.status, "partial")
                    codes = {d.code for d in partial.diagnostics}
                    self.assertIn("unsupported_modality", codes)
                    self.assertIn("truncated_pulse", codes)

                    # 7. Footgun: empty selection (experimental data in simulated catalog)
                    empty_raw = await session.call_tool(  # type: ignore[attr-defined]
                        "analyze_dcr",
                        {"selection": {"origin": "experimental"}},
                    )
                    self.assertFalse(empty_raw.is_error)
                    empty = DCRResult.model_validate(_extract_tool_payload(empty_raw))
                    self.assertEqual(empty.status, "not_applicable")
                    self.assertEqual([d.code for d in empty.diagnostics], ["no_matching_datasets"])

        asyncio.run(_run())

    def test_measured_bda_catalog_discovery_and_dcr_over_live_stdio(self) -> None:
        bda_catalog_dir = _resolve_bda_catalog_dir()
        if bda_catalog_dir is None:
            self.skipTest(
                "No measured BDA catalog found at examples/generated/bda-protocol-catalog "
                "(or BATTERY_BDA_CATALOG). Build one with: "
                "python -m examples.bda_starter /path/to/bda-canonical/0.2.0 "
                "examples/generated/bda-protocol-catalog --all"
            )

        async def _run() -> None:
            async with _open_live_mcp_session(bda_catalog_dir) as (session, _):
                tools_response = await session.list_tools()  # type: ignore[attr-defined]
                dcr_tool = next(t for t in tools_response.tools if t.name == "analyze_dcr")
                accepted_modalities = set(dcr_tool.meta["accepted_modalities"])

                # Discover real experimental datasets from the catalog
                catalog_raw = await session.call_tool("list_datasets", {})  # type: ignore[attr-defined]
                self.assertFalse(catalog_raw.is_error)
                catalog = DatasetCatalogResult.model_validate(_extract_tool_payload(catalog_raw))
                self.assertGreater(catalog.total_count, 0)

                pulse_entries = [
                    entry
                    for entry in catalog.datasets
                    if entry.dataset.origin == "experimental"
                    and entry.dataset.modality in accepted_modalities
                    and entry.protocol_family in {"hppc", "dcir", "pulse"}
                ]
                self.assertGreater(len(pulse_entries), 0)
                dataset_ids = [entry.dataset.dataset_id for entry in pulse_entries]

                # Footgun on archival measured data without cell_id: group_by=["cell"] warns
                if all(entry.cell_id is None for entry in pulse_entries):
                    bad_group_raw = await session.call_tool(  # type: ignore[attr-defined]
                        "analyze_dcr",
                        {
                            "selection": {"dataset_ids": [dataset_ids[0]]},
                            "method": {"measurement_times_s": [1.0]},
                            "group_by": ["cell"],
                        },
                    )
                    self.assertFalse(bad_group_raw.is_error)
                    bad_group = DCRResult.model_validate(_extract_tool_payload(bad_group_raw))
                    self.assertIn("missing_group_key", {d.code for d in bad_group.diagnostics})

                # Run DCR on the discovered real experimental pulse datasets
                dcr_raw = await session.call_tool(  # type: ignore[attr-defined]
                    "analyze_dcr",
                    {
                        "selection": {"dataset_ids": dataset_ids},
                        "method": {"measurement_times_s": [1.0, 10.0]},
                    },
                )
                self.assertFalse(dcr_raw.is_error)
                result = DCRResult.model_validate(_extract_tool_payload(dcr_raw))
                self.assertIn(result.status, {"success", "partial"})
                self.assertGreater(len(result.summaries), 0)
                self.assertTrue(
                    all(ds.origin == "experimental" for ds in result.provenance.input_datasets)
                )
                analyzed = [s for s in result.summaries if s.pulses_analyzed > 0]
                self.assertGreater(len(analyzed), 0)
                for summary in analyzed:
                    assert summary.median_resistance_ohm is not None
                    self.assertTrue(isfinite(summary.median_resistance_ohm))
                    self.assertGreater(summary.median_resistance_ohm, 0.0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
