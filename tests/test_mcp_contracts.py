"""Deterministic CI contract checks preventing ignored or undocumented MCP tool inputs."""

import asyncio
import importlib.util
import unittest
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from types import UnionType
from typing import Union, get_args, get_origin

import polars as pl
from pydantic import BaseModel, ValidationError

from battery.data.adapters.parquet import (
    LocalArtifactStore,
    LocalParquetRepository,
    ParquetCatalog,
)
from battery.tools.mcp_server import call_mcp_tool, create_mcp_server, list_mcp_tools
from battery.tools.runtime import build_default_registry
from battery.tools.schemas import (
    DatasetCatalogRequest,
    DatasetCatalogResult,
    DCRRequest,
    DCRResult,
)
from examples.synthetic_database import write_synthetic_database

_MCP_AVAILABLE = importlib.util.find_spec("mcp") is not None


def _unwrap_model_type(annotation: object) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        for arg in get_args(annotation):
            nested = _unwrap_model_type(arg)
            if nested is not None:
                return nested
    return None


def _leaf_field_paths(model_type: type[BaseModel], prefix: str = "") -> set[str]:
    paths: set[str] = set()
    for field_name, field_info in model_type.model_fields.items():
        path = f"{prefix}.{field_name}" if prefix else field_name
        nested = _unwrap_model_type(field_info.annotation)
        if nested is not None:
            paths.update(_leaf_field_paths(nested, prefix=path))
        else:
            paths.add(path)
    return paths


class MCPContractAuditTests(unittest.TestCase):
    """CI invariants enforced across every registered MCP tool without optional extras."""

    def test_all_registered_tools_have_strict_documented_schemas_and_metadata(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=1, aging_cycles=1)
            registry = build_default_registry(repo=LocalParquetRepository(root))
            tool_defs = list_mcp_tools(registry)
            self.assertGreater(len(tool_defs), 0)

            for tool_def in tool_defs:
                name = str(tool_def["name"])
                input_schema = tool_def["inputSchema"]
                assert isinstance(input_schema, Mapping)
                self.assertFalse(
                    input_schema.get("additionalProperties", True),
                    f"{name} root inputSchema must forbid additionalProperties",
                )
                props = input_schema.get("properties", {})
                assert isinstance(props, Mapping)
                for field_name, field_schema in props.items():
                    assert isinstance(field_schema, Mapping)
                    self.assertTrue(
                        field_schema.get("description"),
                        f"{name}.{field_name} must declare a schema description",
                    )

                defs = input_schema.get("$defs", {})
                assert isinstance(defs, Mapping)
                for def_name, def_schema in defs.items():
                    assert isinstance(def_schema, Mapping)
                    self.assertFalse(
                        def_schema.get("additionalProperties", True),
                        f"{name}.$defs.{def_name} must forbid additionalProperties",
                    )
                    def_props = def_schema.get("properties", {})
                    assert isinstance(def_props, Mapping)
                    for field_name, field_schema in def_props.items():
                        assert isinstance(field_schema, Mapping)
                        self.assertTrue(
                            field_schema.get("description"),
                            f"{name}.$defs.{def_name}.{field_name} must declare a description",
                        )

                meta = tool_def["meta"]
                assert isinstance(meta, Mapping)
                self.assertEqual(meta["name"], name)
                self.assertTrue(meta["version"])
                self.assertTrue(meta["accepted_modalities"])
                self.assertTrue(meta["produces"])

    def test_all_registered_tools_reject_unknown_top_level_and_nested_fields(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=1, aging_cycles=1)
            artifacts_dir = Path(tmp) / "artifacts"
            repo = LocalParquetRepository(root)
            store = LocalArtifactStore(artifacts_dir)
            registry = build_default_registry(repo=repo, artifact_store=store)

            for cap in registry.list_capabilities():
                tool = registry.get(cap.name, cap.version)
                with self.subTest(tool=cap.name, scope="top_level"):
                    with self.assertRaises(ValidationError):
                        call_mcp_tool(registry, cap.name, {"__unexpected_mcp_field__": 1})

                for field_name, field_info in tool.request_type.model_fields.items():
                    nested = _unwrap_model_type(field_info.annotation)
                    if nested is None:
                        continue
                    with self.subTest(tool=cap.name, scope=f"nested:{field_name}"):
                        with self.assertRaises(ValidationError):
                            call_mcp_tool(
                                registry,
                                cap.name,
                                {field_name: {"__unexpected_nested_field__": 1}},
                            )

            if _MCP_AVAILABLE:
                from mcp.server.mcpserver.exceptions import ToolError

                server = create_mcp_server(repo=repo)

                async def _check_mcp_server_rejects_extras() -> None:
                    for cap in registry.list_capabilities():
                        with self.assertRaises(ToolError):
                            await server.call_tool(cap.name, {"__unexpected_mcp_field__": 1})  # type: ignore[attr-defined]

                asyncio.run(_check_mcp_server_rejects_extras())

    def test_list_datasets_honors_every_declared_input_field(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=2, aging_cycles=1)
            artifacts_dir = Path(tmp) / "artifacts"
            repo = LocalParquetRepository(root)
            store = LocalArtifactStore(artifacts_dir)
            registry = build_default_registry(repo=repo, artifact_store=store)

            baseline = DatasetCatalogResult.model_validate(
                call_mcp_tool(registry, "list_datasets", {})
            )
            self.assertGreater(baseline.total_count, 2)
            sample = baseline.datasets[0]
            assert sample.cell_id is not None
            assert sample.design_id is not None

            # Every leaf input field of DatasetCatalogRequest must have a behavioral check.
            checks: dict[str, Callable[[], None]] = {
                "selection.dataset_ids": lambda: self.assertEqual(
                    DatasetCatalogResult.model_validate(
                        call_mcp_tool(
                            registry,
                            "list_datasets",
                            {"selection": {"dataset_ids": [sample.dataset.dataset_id]}},
                        )
                    ).total_count,
                    1,
                ),
                "selection.cell_ids": lambda: self.assertLess(
                    DatasetCatalogResult.model_validate(
                        call_mcp_tool(
                            registry,
                            "list_datasets",
                            {"selection": {"cell_ids": [sample.cell_id]}},
                        )
                    ).total_count,
                    baseline.total_count,
                ),
                "selection.design_ids": lambda: self.assertLess(
                    DatasetCatalogResult.model_validate(
                        call_mcp_tool(
                            registry,
                            "list_datasets",
                            {"selection": {"design_ids": [sample.design_id]}},
                        )
                    ).total_count,
                    baseline.total_count,
                ),
                "selection.test_run_ids": lambda: self.assertEqual(
                    DatasetCatalogResult.model_validate(
                        call_mcp_tool(
                            registry,
                            "list_datasets",
                            {"selection": {"test_run_ids": ["nonexistent-run"]}},
                        )
                    ).total_count,
                    0,
                ),
                "selection.protocol_family": lambda: self.assertLess(
                    DatasetCatalogResult.model_validate(
                        call_mcp_tool(
                            registry,
                            "list_datasets",
                            {"selection": {"protocol_family": "hppc"}},
                        )
                    ).total_count,
                    baseline.total_count,
                ),
                "selection.origin": lambda: self.assertEqual(
                    DatasetCatalogResult.model_validate(
                        call_mcp_tool(
                            registry,
                            "list_datasets",
                            {"selection": {"origin": "experimental"}},
                        )
                    ).total_count,
                    0,
                ),
            }

            declared = _leaf_field_paths(DatasetCatalogRequest)
            self.assertEqual(
                set(checks.keys()),
                declared,
                "Every DatasetCatalogRequest leaf field must have a sensitivity check",
            )
            for field_path, check_fn in checks.items():
                with self.subTest(field=field_path):
                    check_fn()

    def test_analyze_dcr_honors_every_declared_input_field(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=2, aging_cycles=1)
            catalog_path = root / "catalog.json"
            catalog = ParquetCatalog.model_validate_json(catalog_path.read_bytes())
            # Give designs active_area_cm2 so normalize_by_area can be verified end-to-end
            updated_designs = tuple(
                design.model_copy(
                    update={
                        "positive_electrode": design.positive_electrode.model_copy(
                            update={"active_area_cm2": 20.0}
                        )
                    }
                )
                for design in catalog.designs
            )
            catalog_path.write_text(
                catalog.model_copy(update={"designs": updated_designs}).model_dump_json(),
                encoding="utf-8",
            )

            artifacts_dir = Path(tmp) / "artifacts"
            repo = LocalParquetRepository(root)
            store = LocalArtifactStore(artifacts_dir)
            registry = build_default_registry(repo=repo, artifact_store=store)

            hppc = repo.list_datasets(protocol_family="hppc")
            first_ds = hppc[0]
            assert first_ds.source.cell_id is not None
            first_cell = repo.get_cell(first_ds.source.cell_id)

            def _run_dcr(payload: dict[str, object]) -> DCRResult:
                return DCRResult.model_validate(call_mcp_tool(registry, "analyze_dcr", payload))

            def _check_interpolation() -> None:
                linear = _run_dcr(
                    {
                        "selection": {"dataset_ids": [first_ds.dataset_id]},
                        "method": {"measurement_times_s": [0.15], "interpolation": "linear"},
                    }
                )
                nearest = _run_dcr(
                    {
                        "selection": {"dataset_ids": [first_ds.dataset_id]},
                        "method": {"measurement_times_s": [0.15], "interpolation": "nearest"},
                    }
                )
                assert linear.summaries[0].median_resistance_ohm is not None
                assert nearest.summaries[0].median_resistance_ohm is not None
                self.assertNotAlmostEqual(
                    linear.summaries[0].median_resistance_ohm,
                    nearest.summaries[0].median_resistance_ohm,
                    places=6,
                )

            def _check_normalize_by_area() -> None:
                with_area = _run_dcr(
                    {
                        "selection": {"dataset_ids": [first_ds.dataset_id]},
                        "method": {"measurement_times_s": [10.0], "normalize_by_area": True},
                    }
                )
                without_area = _run_dcr(
                    {
                        "selection": {"dataset_ids": [first_ds.dataset_id]},
                        "method": {"measurement_times_s": [10.0], "normalize_by_area": False},
                    }
                )
                with_df = pl.read_parquet(artifacts_dir / with_area.artifacts[0].uri)
                without_df = pl.read_parquet(artifacts_dir / without_area.artifacts[0].uri)
                asr = with_df["area_specific_resistance_ohm_cm2"][0]
                res = with_df["resistance_ohm"][0]
                self.assertIsNotNone(asr)
                self.assertAlmostEqual(asr, res * 20.0, places=5)
                self.assertIsNone(without_df["area_specific_resistance_ohm_cm2"][0])

            base = _run_dcr({"selection": {"protocol_family": "hppc"}})
            self.assertEqual(base.status, "success")

            checks: dict[str, Callable[[], None]] = {
                "selection.dataset_ids": lambda: self.assertEqual(
                    len(
                        _run_dcr(
                            {"selection": {"dataset_ids": [first_ds.dataset_id]}}
                        ).provenance.input_datasets
                    ),
                    1,
                ),
                "selection.cell_ids": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {
                                "cell_ids": [first_cell.cell_id],
                                "protocol_family": "hppc",
                            }
                        }
                    )
                    .summaries[0]
                    .cells_analyzed,
                    1,
                ),
                "selection.design_ids": lambda: self.assertLess(
                    _run_dcr(
                        {
                            "selection": {
                                "design_ids": [first_cell.design_id],
                                "protocol_family": "hppc",
                            }
                        }
                    )
                    .summaries[0]
                    .cells_analyzed,
                    base.summaries[0].cells_analyzed,
                ),
                "selection.test_run_ids": lambda: self.assertEqual(
                    _run_dcr({"selection": {"test_run_ids": ["nonexistent-run"]}}).status,
                    "not_applicable",
                ),
                "selection.protocol_family": lambda: self.assertEqual(
                    _run_dcr({"selection": {"protocol_family": "eis"}}).status,
                    "not_applicable",
                ),
                "selection.origin": lambda: self.assertEqual(
                    _run_dcr({"selection": {"origin": "experimental"}}).status,
                    "not_applicable",
                ),
                "selection.cycle_range.minimum": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {
                                "dataset_ids": [first_ds.dataset_id],
                                "cycle_range": {"minimum": 99, "maximum": 100},
                            }
                        }
                    ).status,
                    "not_applicable",
                ),
                "selection.cycle_range.maximum": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {
                                "dataset_ids": [first_ds.dataset_id],
                                "cycle_range": {"minimum": 0, "maximum": 0},
                            }
                        }
                    ).status,
                    "not_applicable",
                ),
                "selection.temperature_range_c.minimum": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {
                                "dataset_ids": [first_ds.dataset_id],
                                "temperature_range_c": {"minimum": 40.0, "maximum": 50.0},
                            }
                        }
                    ).status,
                    "not_applicable",
                ),
                "selection.temperature_range_c.maximum": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {
                                "dataset_ids": [first_ds.dataset_id],
                                "temperature_range_c": {"minimum": 0.0, "maximum": 10.0},
                            }
                        }
                    ).status,
                    "not_applicable",
                ),
                "group_by": lambda: self.assertEqual(
                    len(
                        _run_dcr(
                            {
                                "selection": {"protocol_family": "hppc"},
                                "group_by": ["design"],
                            }
                        ).summaries
                    ),
                    9,
                ),
                "include_diagnostics": lambda: self.assertLess(
                    len(
                        _run_dcr(
                            {
                                "selection": {"cell_ids": [first_cell.cell_id]},
                                "include_diagnostics": False,
                            }
                        ).diagnostics
                    ),
                    len(
                        _run_dcr(
                            {
                                "selection": {"cell_ids": [first_cell.cell_id]},
                                "include_diagnostics": True,
                            }
                        ).diagnostics
                    ),
                ),
                "method.method_version": lambda: self.assertEqual(
                    base.provenance.method_version,
                    "1.0",
                ),
                "method.measurement_times_s": lambda: self.assertEqual(
                    [
                        s.measurement_time_s
                        for s in _run_dcr(
                            {
                                "selection": {"dataset_ids": [first_ds.dataset_id]},
                                "method": {"measurement_times_s": [5.0]},
                            }
                        ).summaries
                    ],
                    [5.0],
                ),
                "method.baseline_window_s": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {"dataset_ids": [first_ds.dataset_id]},
                            "method": {"baseline_window_s": 20.0},
                        }
                    ).status,
                    "not_applicable",
                ),
                "method.minimum_current_change_a": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {"dataset_ids": [first_ds.dataset_id]},
                            "method": {"minimum_current_change_a": 100.0},
                        }
                    ).status,
                    "not_applicable",
                ),
                "method.interpolation": _check_interpolation,
                "method.maximum_interpolation_gap_s": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {"dataset_ids": [first_ds.dataset_id]},
                            "method": {
                                "measurement_times_s": [0.15],
                                "maximum_interpolation_gap_s": 0.01,
                            },
                        }
                    ).status,
                    "not_applicable",
                ),
                "method.normalize_by_area": _check_normalize_by_area,
                "segmentation.method_version": lambda: self.assertEqual(
                    base.provenance.resolved_config["segmentation"]["method_version"],  # type: ignore[index]
                    "1.0",
                ),
                "segmentation.current_threshold_a": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {"dataset_ids": [first_ds.dataset_id]},
                            "segmentation": {"current_threshold_a": 100.0},
                        }
                    ).status,
                    "not_applicable",
                ),
                "segmentation.minimum_duration_s": lambda: self.assertEqual(
                    _run_dcr(
                        {
                            "selection": {"dataset_ids": [first_ds.dataset_id]},
                            "segmentation": {"minimum_duration_s": 30.0},
                        }
                    ).status,
                    "not_applicable",
                ),
            }

            declared = _leaf_field_paths(DCRRequest)
            self.assertEqual(
                set(checks.keys()),
                declared,
                "Every DCRRequest leaf field must have a sensitivity check",
            )
            for field_path, check_fn in checks.items():
                with self.subTest(field=field_path):
                    check_fn()


if __name__ == "__main__":
    unittest.main()
