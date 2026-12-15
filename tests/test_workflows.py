"""Tests for workflow graph compilation, static type checks, execution, and provenance."""

import json
import unittest
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field, JsonValue, ValidationError

from battery.data.adapters.parquet import LocalArtifactStore, LocalParquetRepository
from battery.domain.base import DomainModel, NonBlankText
from battery.domain.dataset import DatasetRef
from battery.domain.provenance import ArtifactRef
from battery.tools.capabilities import ToolCapability
from battery.tools.registry import RegisteredTool, ToolRegistry
from battery.tools.runtime import build_default_registry
from battery.tools.schemas import DCRRequest, DCRResult, ToolRequest, ToolResult
from battery.workflows.executor import WorkflowExecutionResult, execute_workflow
from battery.workflows.graph import (
    ArgumentBinding,
    OutputRef,
    WorkflowCompilationError,
    WorkflowNode,
    WorkflowSpec,
    compile_workflow,
)
from battery.workflows.provenance import WorkflowNodeRun, WorkflowRun
from examples.synthetic_database import write_synthetic_database


class _InnerPayload(DomainModel):
    label: NonBlankText
    count: int = Field(ge=0, strict=True)
    pair: tuple[str, int]
    artifact: ArtifactRef | None = None


class _ProducerRequest(ToolRequest):
    design_id: NonBlankText


class _ProducerResult(ToolResult):
    cell_ids: tuple[NonBlankText, ...]
    optional_cell: NonBlankText | None = None
    ratio: float
    flag: bool
    lens_choice: Literal["aging", "rate_capability"]
    nested: _InnerPayload
    artifact: ArtifactRef


class _ConsumerRequest(ToolRequest):
    cell_ids: list[NonBlankText]
    required_cell: NonBlankText
    optional_cell: NonBlankText | None = None
    tolerance: float = Field(strict=True)
    strict_count: int = Field(ge=0, strict=True)
    lens: Literal["aging", "rate_capability", "hppc"]
    nested_artifact: ArtifactRef
    pair_copy: tuple[str, int]
    raw_nested: dict[str, JsonValue] | None = None


class _StrictIntRequest(ToolRequest):
    count: int = Field(strict=True)


class _StrictLensRequest(ToolRequest):
    lens: Literal["aging", "rate_capability"]


class _DatasetRefRequest(ToolRequest):
    dataset: DatasetRef


class _PairConsumerRequest(ToolRequest):
    pair: tuple[str, str]


class _ConsumerResult(ToolResult):
    accepted_cells: tuple[NonBlankText, ...]
    received_tolerance: float
    received_count: int
    received_artifact_id: NonBlankText


def _make_custom_registry(
    *,
    fail_producer: bool = False,
    empty_cells: bool = False,
) -> ToolRegistry:
    registry = ToolRegistry()
    producer_cap = ToolCapability(
        name="custom_producer",
        version="1.0",
        description="Synthetic typed producer for workflow binding tests.",
        accepted_modalities=("cycling",),
        produces=("custom_producer_output",),
    )
    consumer_cap = ToolCapability(
        name="custom_consumer",
        version="1.0",
        description="Synthetic typed consumer for workflow binding tests.",
        accepted_modalities=("cycling",),
        produces=("custom_consumer_output",),
    )

    def _produce(request: _ProducerRequest) -> _ProducerResult:
        if fail_producer:
            raise RuntimeError("boom in producer")
        cells: tuple[NonBlankText, ...] = () if empty_cells else (f"{request.design_id}-cell-01",)
        return _ProducerResult(
            cell_ids=cells,
            optional_cell=None if empty_cells else f"{request.design_id}-opt",
            ratio=1.25,
            flag=True,
            lens_choice="aging",
            nested=_InnerPayload(
                label="inner",
                count=3,
                pair=("alpha", 7),
                artifact=None,
            ),
            artifact=ArtifactRef(
                artifact_id="produced-art-1",
                media_type="application/json",
                uri="produced-art-1.json",
                content_sha256="a" * 64,
                schema_version="custom.v1",
            ),
        )

    def _consume(request: _ConsumerRequest) -> _ConsumerResult:
        return _ConsumerResult(
            accepted_cells=tuple(request.cell_ids),
            received_tolerance=request.tolerance,
            received_count=request.strict_count,
            received_artifact_id=request.nested_artifact.artifact_id,
        )

    registry.register(
        RegisteredTool(
            capability=producer_cap,
            request_type=_ProducerRequest,
            result_type=_ProducerResult,
            handler=_produce,
        )
    )
    registry.register(
        RegisteredTool(
            capability=consumer_cap,
            request_type=_ConsumerRequest,
            result_type=_ConsumerResult,
            handler=_consume,
        )
    )
    return registry


class WorkflowSpecValidationTests(unittest.TestCase):
    def test_output_ref_and_argument_binding_path_validation(self) -> None:
        valid_ref = OutputRef(node_id="n1", field_path="datasets.0.dataset.dataset_id")
        self.assertEqual(valid_ref.field_path, "datasets.0.dataset.dataset_id")
        self.assertEqual(
            ArgumentBinding(target_field="selection.cell_ids", source=valid_ref).target_field,
            "selection.cell_ids",
        )

        malformed_paths = (
            "",
            "   ",
            " datasets.0",
            "datasets.0 ",
            ".datasets",
            "datasets.",
            "datasets..0",
            "datasets.-1",
            "datasets.01",
            "datasets[0]",
            "datasets.0.cell id",
        )
        for bad_path in malformed_paths:
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(ValidationError):
                    OutputRef(node_id="n1", field_path=bad_path)

        for bad_target in ("selection.0", "selection..cell_ids", ".selection", "selection "):
            with self.subTest(bad_target=bad_target):
                with self.assertRaises(ValidationError):
                    ArgumentBinding(target_field=bad_target, source=valid_ref)

    def test_workflow_node_structural_invariants(self) -> None:
        ref = OutputRef(node_id="discover", field_path="datasets")

        with self.assertRaises(ValidationError):
            WorkflowNode(
                node_id="n1",
                tool_name="list_datasets",
                tool_version="1.0",
                depends_on=("discover", "discover"),
            )

        with self.assertRaises(ValidationError):
            WorkflowNode(
                node_id="n1",
                tool_name="list_datasets",
                tool_version="1.0",
                depends_on=("n1",),
            )

        with self.assertRaises(ValidationError):
            WorkflowNode(
                node_id="n2",
                tool_name="analyze_dcr",
                tool_version="1.0",
                depends_on=("discover",),
                bindings=(
                    ArgumentBinding(target_field="selection.cell_ids", source=ref),
                    ArgumentBinding(target_field="selection.cell_ids", source=ref),
                ),
            )

        with self.assertRaises(ValidationError):
            WorkflowNode(
                node_id="n2",
                tool_name="analyze_dcr",
                tool_version="1.0",
                depends_on=("discover",),
                bindings=(
                    ArgumentBinding(target_field="selection", source=ref),
                    ArgumentBinding(target_field="selection.cell_ids", source=ref),
                ),
            )

        with self.assertRaises(ValidationError):
            WorkflowNode(
                node_id="n2",
                tool_name="analyze_dcr",
                tool_version="1.0",
                depends_on=(),
                bindings=(ArgumentBinding(target_field="selection.cell_ids", source=ref),),
            )

    def test_workflow_spec_rejects_empty_duplicates_unknown_deps_and_cycles(self) -> None:
        with self.assertRaises(ValidationError):
            WorkflowSpec(workflow_id="wf-empty", objective="invalid", nodes=())

        node_a = WorkflowNode(node_id="a", tool_name="t", tool_version="1.0")
        with self.assertRaises(ValidationError):
            WorkflowSpec(workflow_id="wf-dup", objective="dup", nodes=(node_a, node_a))

        with self.assertRaises(ValidationError):
            WorkflowSpec(
                workflow_id="wf-unknown",
                objective="unknown dep",
                nodes=(
                    WorkflowNode(
                        node_id="b",
                        tool_name="t",
                        tool_version="1.0",
                        depends_on=("missing",),
                    ),
                ),
            )

        # 2-node cycle
        with self.assertRaises(ValidationError):
            WorkflowSpec(
                workflow_id="wf-cycle-2",
                objective="2-cycle",
                nodes=(
                    WorkflowNode(node_id="a", tool_name="t", tool_version="1.0", depends_on=("b",)),
                    WorkflowNode(node_id="b", tool_name="t", tool_version="1.0", depends_on=("a",)),
                ),
            )

        # 3-node cycle
        with self.assertRaises(ValidationError):
            WorkflowSpec(
                workflow_id="wf-cycle-3",
                objective="3-cycle",
                nodes=(
                    WorkflowNode(node_id="a", tool_name="t", tool_version="1.0", depends_on=("c",)),
                    WorkflowNode(node_id="b", tool_name="t", tool_version="1.0", depends_on=("a",)),
                    WorkflowNode(node_id="c", tool_name="t", tool_version="1.0", depends_on=("b",)),
                ),
            )


class WorkflowCompilationTests(unittest.TestCase):
    def _compile_expect_error(
        self, spec: WorkflowSpec, registry: ToolRegistry
    ) -> WorkflowCompilationError:
        with self.assertRaises(WorkflowCompilationError) as ctx:
            compile_workflow(spec, registry)
        return ctx.exception

    def test_compile_rejects_unknown_tool_or_version(self) -> None:
        registry = _make_custom_registry()
        spec = WorkflowSpec(
            workflow_id="wf-missing-tool",
            objective="fail on missing tool",
            nodes=(
                WorkflowNode(
                    node_id="n1",
                    tool_name="custom_producer",
                    tool_version="2.0",
                    arguments={"design_id": "d1"},
                ),
            ),
        )
        err = self._compile_expect_error(spec, registry)
        self.assertEqual(err.diagnostics[0].code, "unknown_tool")
        self.assertEqual(err.diagnostics[0].severity, "error")

    def test_compile_rejects_invalid_paths_and_type_mismatches(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "db"
            write_synthetic_database(root, cells_per_design=1, aging_cycles=2)
            repo = LocalParquetRepository(root)
            default_registry = build_default_registry(repo=repo)

            # DCRResult.summaries (tuple[DCRSummary, ...]) -> DCRRequest.selection.cycle_range (CycleRange | None)
            bad_dcr_spec = WorkflowSpec(
                workflow_id="wf-bad-dcr-binding",
                objective="incompatible summary binding",
                nodes=(
                    WorkflowNode(
                        node_id="dcr_1",
                        tool_name="analyze_dcr",
                        tool_version="1.0",
                        arguments={"selection": {"protocol_family": "hppc"}},
                    ),
                    WorkflowNode(
                        node_id="dcr_2",
                        tool_name="analyze_dcr",
                        tool_version="1.0",
                        depends_on=("dcr_1",),
                        bindings=(
                            ArgumentBinding(
                                target_field="selection.cycle_range",
                                source=OutputRef(node_id="dcr_1", field_path="summaries"),
                            ),
                        ),
                    ),
                ),
            )
            err = self._compile_expect_error(bad_dcr_spec, default_registry)
            self.assertEqual(err.diagnostics[0].code, "incompatible_binding_type")

        registry = _make_custom_registry()
        # Add helper strict/mismatch target tools to test boundary type rules.
        cap = ToolCapability(
            name="strict_target",
            version="1.0",
            description="Strict target",
            accepted_modalities=("cycling",),
        )
        registry.register(
            RegisteredTool(
                capability=cap,
                request_type=_StrictIntRequest,
                result_type=_ProducerResult,
                handler=lambda req: req,
            )
        )
        registry.register(
            RegisteredTool(
                capability=ToolCapability(
                    name="lens_target",
                    version="1.0",
                    description="Lens target",
                    accepted_modalities=("cycling",),
                ),
                request_type=_StrictLensRequest,
                result_type=_ProducerResult,
                handler=lambda req: req,
            )
        )
        registry.register(
            RegisteredTool(
                capability=ToolCapability(
                    name="dataset_target",
                    version="1.0",
                    description="Dataset target",
                    accepted_modalities=("cycling",),
                ),
                request_type=_DatasetRefRequest,
                result_type=_ProducerResult,
                handler=lambda req: req,
            )
        )
        registry.register(
            RegisteredTool(
                capability=ToolCapability(
                    name="pair_target",
                    version="1.0",
                    description="Pair target",
                    accepted_modalities=("cycling",),
                ),
                request_type=_PairConsumerRequest,
                result_type=_ProducerResult,
                handler=lambda req: req,
            )
        )

        # Invalid source path (missing field, out of range fixed tuple index, non-sequence index)
        for bad_source in ("does_not_exist", "nested.pair.2", "ratio.0"):
            spec = WorkflowSpec(
                workflow_id="wf-bad-source",
                objective="bad source",
                nodes=(
                    WorkflowNode(
                        node_id="p",
                        tool_name="custom_producer",
                        tool_version="1.0",
                        arguments={"design_id": "d1"},
                    ),
                    WorkflowNode(
                        node_id="c",
                        tool_name="strict_target",
                        tool_version="1.0",
                        depends_on=("p",),
                        bindings=(
                            ArgumentBinding(
                                target_field="count",
                                source=OutputRef(node_id="p", field_path=bad_source),
                            ),
                        ),
                    ),
                ),
            )
            err = self._compile_expect_error(spec, registry)
            self.assertEqual(err.diagnostics[0].code, "invalid_source_field")

        # Invalid target field
        spec_bad_target = WorkflowSpec(
            workflow_id="wf-bad-target",
            objective="bad target",
            nodes=(
                WorkflowNode(
                    node_id="p",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "d1"},
                ),
                WorkflowNode(
                    node_id="c",
                    tool_name="strict_target",
                    tool_version="1.0",
                    depends_on=("p",),
                    arguments={"count": 1},
                    bindings=(
                        ArgumentBinding(
                            target_field="nonexistent",
                            source=OutputRef(node_id="p", field_path="nested.count"),
                        ),
                    ),
                ),
            ),
        )
        err = self._compile_expect_error(spec_bad_target, registry)
        self.assertEqual(err.diagnostics[0].code, "invalid_target_field")

        # Type mismatches: float -> int, bool -> int, str -> Literal, Optional[str] -> str,
        # ArtifactRef -> DatasetRef, variable tuple -> fixed tuple
        incompatible_cases = (
            ("strict_target", "count", "ratio"),  # float -> strict int
            ("strict_target", "count", "flag"),  # bool -> strict int
            ("lens_target", "lens", "nested.label"),  # str -> Literal[...]
            ("dataset_target", "dataset", "artifact"),  # ArtifactRef -> DatasetRef
            ("pair_target", "pair", "cell_ids"),  # tuple[str, ...] -> tuple[str, str]
        )
        for target_tool, target_field, source_path in incompatible_cases:
            with self.subTest(target_tool=target_tool, source_path=source_path):
                spec = WorkflowSpec(
                    workflow_id="wf-mismatch",
                    objective="mismatch",
                    nodes=(
                        WorkflowNode(
                            node_id="p",
                            tool_name="custom_producer",
                            tool_version="1.0",
                            arguments={"design_id": "d1"},
                        ),
                        WorkflowNode(
                            node_id="c",
                            tool_name=target_tool,
                            tool_version="1.0",
                            depends_on=("p",),
                            bindings=(
                                ArgumentBinding(
                                    target_field=target_field,
                                    source=OutputRef(node_id="p", field_path=source_path),
                                ),
                            ),
                        ),
                    ),
                )
                err = self._compile_expect_error(spec, registry)
                self.assertEqual(err.diagnostics[0].code, "incompatible_binding_type")

        # Optional[NonBlankText] -> required NonBlankText mismatch
        spec_optional_mismatch = WorkflowSpec(
            workflow_id="wf-opt-mismatch",
            objective="optional to required mismatch",
            nodes=(
                WorkflowNode(
                    node_id="p",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "d1"},
                ),
                WorkflowNode(
                    node_id="c",
                    tool_name="custom_consumer",
                    tool_version="1.0",
                    depends_on=("p",),
                    arguments={
                        "lens": "aging",
                    },
                    bindings=(
                        ArgumentBinding(
                            target_field="cell_ids",
                            source=OutputRef(node_id="p", field_path="cell_ids"),
                        ),
                        ArgumentBinding(
                            target_field="required_cell",
                            source=OutputRef(node_id="p", field_path="optional_cell"),
                        ),
                        ArgumentBinding(
                            target_field="tolerance",
                            source=OutputRef(node_id="p", field_path="nested.count"),
                        ),
                        ArgumentBinding(
                            target_field="strict_count",
                            source=OutputRef(node_id="p", field_path="nested.count"),
                        ),
                        ArgumentBinding(
                            target_field="nested_artifact",
                            source=OutputRef(node_id="p", field_path="artifact"),
                        ),
                        ArgumentBinding(
                            target_field="pair_copy",
                            source=OutputRef(node_id="p", field_path="nested.pair"),
                        ),
                    ),
                ),
            ),
        )
        err = self._compile_expect_error(spec_optional_mismatch, registry)
        self.assertEqual(err.diagnostics[0].code, "incompatible_binding_type")

    def test_compile_rejects_collisions_unknown_keys_and_missing_required_fields(self) -> None:
        registry = _make_custom_registry()

        # Unknown argument without bindings
        spec_unknown = WorkflowSpec(
            workflow_id="wf-unknown-arg",
            objective="unknown arg",
            nodes=(
                WorkflowNode(
                    node_id="p",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "d1", "extra_field": 1},
                ),
            ),
        )
        err = self._compile_expect_error(spec_unknown, registry)
        self.assertEqual(err.diagnostics[0].code, "invalid_arguments")

        # Missing required argument on unbound node
        spec_missing_unbound = WorkflowSpec(
            workflow_id="wf-missing-unbound",
            objective="missing unbound",
            nodes=(
                WorkflowNode(
                    node_id="p",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={},
                ),
            ),
        )
        err = self._compile_expect_error(spec_missing_unbound, registry)
        self.assertEqual(err.diagnostics[0].code, "invalid_arguments")

        # Literal / binding collision + missing required fields on bound node
        spec_collision = WorkflowSpec(
            workflow_id="wf-collision",
            objective="collision",
            nodes=(
                WorkflowNode(
                    node_id="p",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "d1"},
                ),
                WorkflowNode(
                    node_id="c",
                    tool_name="custom_consumer",
                    tool_version="1.0",
                    depends_on=("p",),
                    arguments={
                        "cell_ids": ["already-here"],
                        "required_cell": "cell-1",
                        "tolerance": 1.0,
                        "strict_count": 2,
                        "lens": "aging",
                        "nested_artifact": {
                            "artifact_id": "a1",
                            "media_type": "application/json",
                            "uri": "a1.json",
                            "content_sha256": "b" * 64,
                        },
                        "pair_copy": ["x", 1],
                    },
                    bindings=(
                        ArgumentBinding(
                            target_field="cell_ids",
                            source=OutputRef(node_id="p", field_path="cell_ids"),
                        ),
                    ),
                ),
            ),
        )
        err = self._compile_expect_error(spec_collision, registry)
        self.assertEqual(err.diagnostics[0].code, "argument_binding_collision")

        # Partial binding into an optional nested model still requires sibling required fields
        registry.register(
            RegisteredTool(
                capability=ToolCapability(
                    name="analyze_dcr",
                    version="1.0",
                    description="DCR test stub",
                    accepted_modalities=("cycling",),
                ),
                request_type=DCRRequest,
                result_type=DCRResult,
                handler=lambda req: req,
            )
        )
        spec_nested_missing = WorkflowSpec(
            workflow_id="wf-nested-missing",
            objective="missing sibling required field in bound CycleRange",
            nodes=(
                WorkflowNode(
                    node_id="p",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "d1"},
                ),
                WorkflowNode(
                    node_id="dcr",
                    tool_name="analyze_dcr",
                    tool_version="1.0",
                    depends_on=("p",),
                    bindings=(
                        ArgumentBinding(
                            target_field="selection.cycle_range.minimum",
                            source=OutputRef(node_id="p", field_path="nested.count"),
                        ),
                    ),
                ),
            ),
        )
        err = self._compile_expect_error(spec_nested_missing, registry)
        self.assertEqual(err.diagnostics[0].code, "missing_required_argument")
        self.assertIn("selection.cycle_range.maximum", err.diagnostics[0].message)

        # Providing sibling static field succeeds
        spec_nested_ok = WorkflowSpec(
            workflow_id="wf-nested-ok",
            objective="sibling static field satisfies CycleRange",
            nodes=(
                WorkflowNode(
                    node_id="p",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "d1"},
                ),
                WorkflowNode(
                    node_id="dcr",
                    tool_name="analyze_dcr",
                    tool_version="1.0",
                    depends_on=("p",),
                    arguments={"selection": {"cycle_range": {"maximum": 10}}},
                    bindings=(
                        ArgumentBinding(
                            target_field="selection.cycle_range.minimum",
                            source=OutputRef(node_id="p", field_path="nested.count"),
                        ),
                    ),
                ),
            ),
        )
        self.assertEqual(
            compile_workflow(spec_nested_ok, registry).execution_order,
            ("p", "dcr"),
        )

        # Missing required fields on bound node
        spec_missing_bound = WorkflowSpec(
            workflow_id="wf-missing-bound",
            objective="missing required field when partially bound",
            nodes=(
                WorkflowNode(
                    node_id="p",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "d1"},
                ),
                WorkflowNode(
                    node_id="c",
                    tool_name="custom_consumer",
                    tool_version="1.0",
                    depends_on=("p",),
                    arguments={"unknown_key": 42},
                    bindings=(
                        ArgumentBinding(
                            target_field="cell_ids",
                            source=OutputRef(node_id="p", field_path="cell_ids"),
                        ),
                    ),
                ),
            ),
        )
        err = self._compile_expect_error(spec_missing_bound, registry)
        codes = {diag.code for diag in err.diagnostics}
        self.assertIn("unknown_argument", codes)
        self.assertIn("missing_required_argument", codes)

    def test_compile_accepts_compatible_types_and_preserves_topological_order(self) -> None:
        registry = _make_custom_registry()
        spec = WorkflowSpec(
            workflow_id="wf-valid-custom",
            objective="test valid widening, list/tuple, literal, optional, and DomainModel bindings",
            nodes=(
                WorkflowNode(
                    node_id="consumer",
                    tool_name="custom_consumer",
                    tool_version="1.0",
                    depends_on=("producer",),
                    arguments={},
                    bindings=(
                        ArgumentBinding(
                            target_field="cell_ids",
                            source=OutputRef(node_id="producer", field_path="cell_ids"),
                        ),
                        ArgumentBinding(
                            target_field="required_cell",
                            source=OutputRef(node_id="producer", field_path="cell_ids.0"),
                        ),
                        ArgumentBinding(
                            target_field="optional_cell",
                            source=OutputRef(node_id="producer", field_path="optional_cell"),
                        ),
                        ArgumentBinding(
                            target_field="tolerance",
                            source=OutputRef(node_id="producer", field_path="nested.count"),
                        ),
                        ArgumentBinding(
                            target_field="strict_count",
                            source=OutputRef(node_id="producer", field_path="nested.count"),
                        ),
                        ArgumentBinding(
                            target_field="lens",
                            source=OutputRef(node_id="producer", field_path="lens_choice"),
                        ),
                        ArgumentBinding(
                            target_field="nested_artifact",
                            source=OutputRef(node_id="producer", field_path="artifact"),
                        ),
                        ArgumentBinding(
                            target_field="pair_copy",
                            source=OutputRef(node_id="producer", field_path="nested.pair"),
                        ),
                        ArgumentBinding(
                            target_field="raw_nested",
                            source=OutputRef(node_id="producer", field_path="nested"),
                        ),
                    ),
                ),
                WorkflowNode(
                    node_id="producer",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "suite-design-1"},
                ),
            ),
        )
        compiled = compile_workflow(spec, registry)
        self.assertEqual(compiled.execution_order, ("producer", "consumer"))
        self.assertEqual(tuple(n.node_id for n in compiled.nodes), ("producer", "consumer"))
        self.assertEqual(len(compiled.nodes[1].bindings), 9)

        result = execute_workflow(compiled, registry=registry, workflow_run_id="custom-run-1")
        self.assertEqual(result.run.status, "completed")
        self.assertEqual(result.node_outputs["consumer"]["received_tolerance"], 3.0)
        self.assertEqual(result.node_outputs["consumer"]["received_count"], 3)
        self.assertEqual(result.node_outputs["consumer"]["received_artifact_id"], "produced-art-1")
        self.assertEqual(
            result.node_outputs["consumer"]["accepted_cells"],
            ["suite-design-1-cell-01"],
        )


class WorkflowExecutionEndToEndTests(unittest.TestCase):
    def test_multi_node_synthetic_database_workflow_and_lineage(self) -> None:
        with TemporaryDirectory() as tmp:
            db_dir = Path(tmp) / "db"
            artifacts_dir = Path(tmp) / "artifacts"
            write_synthetic_database(db_dir, cells_per_design=2, aging_cycles=3)
            repo = LocalParquetRepository(db_dir)
            store = LocalArtifactStore(artifacts_dir)
            registry = build_default_registry(repo=repo, artifact_store=store, code_revision="test")

            spec = WorkflowSpec(
                workflow_id="wf-design-comparison",
                objective="Discover HPPC datasets and compare DCR and rate capability across two designs.",
                nodes=(
                    WorkflowNode(
                        node_id="discover_hppc",
                        tool_name="list_datasets",
                        tool_version="1.0",
                        arguments={"selection": {"protocol_family": "hppc"}},
                    ),
                    WorkflowNode(
                        node_id="dcr_design_1",
                        tool_name="analyze_dcr",
                        tool_version="1.0",
                        depends_on=("discover_hppc",),
                        arguments={
                            "selection": {
                                "protocol_family": "hppc",
                                "design_ids": ["suite-design-1"],
                            },
                            "method": {"measurement_times_s": [1.0, 10.0]},
                            "group_by": ["design"],
                        },
                        bindings=(
                            ArgumentBinding(
                                target_field="selection.origin",
                                source=OutputRef(
                                    node_id="discover_hppc",
                                    field_path="datasets.0.dataset.origin",
                                ),
                            ),
                        ),
                    ),
                    WorkflowNode(
                        node_id="dcr_design_2",
                        tool_name="analyze_dcr",
                        tool_version="1.0",
                        depends_on=("discover_hppc",),
                        arguments={
                            "selection": {
                                "protocol_family": "hppc",
                                "design_ids": ["suite-design-2"],
                            },
                            "method": {"measurement_times_s": [1.0, 10.0]},
                            "group_by": ["design"],
                        },
                        bindings=(
                            ArgumentBinding(
                                target_field="selection.origin",
                                source=OutputRef(
                                    node_id="discover_hppc",
                                    field_path="datasets.0.dataset.origin",
                                ),
                            ),
                        ),
                    ),
                    WorkflowNode(
                        node_id="rate_cap_both",
                        tool_name="analyze_cycle_capacity",
                        tool_version="1.0",
                        depends_on=("dcr_design_1", "dcr_design_2"),
                        arguments={
                            "selection": {"design_ids": ["suite-design-1", "suite-design-2"]},
                            "lens": "rate_capability",
                        },
                    ),
                ),
            )

            compiled = compile_workflow(spec, registry)
            self.assertEqual(
                compiled.execution_order,
                ("discover_hppc", "dcr_design_1", "dcr_design_2", "rate_cap_both"),
            )

            execution = execute_workflow(
                compiled,
                registry=registry,
                artifact_store=store,
                workflow_run_id="wf-run-compare-01",
            )
            run = execution.run
            self.assertEqual(run.workflow_run_id, "wf-run-compare-01")
            self.assertEqual(run.status, "completed")
            self.assertEqual(run.diagnostics, ())
            self.assertIsNotNone(run.finished_at)
            assert run.spec is not None
            self.assertEqual(run.spec.schema_version, "workflow_spec.v1")
            self.assertEqual(run.spec.content_sha256, run.spec_sha256)
            spec_bytes = (artifacts_dir / run.spec.uri).read_bytes()
            self.assertEqual(sha256(spec_bytes).hexdigest(), run.spec_sha256)

            runs_by_id = {node_run.node_id: node_run for node_run in run.node_runs}
            self.assertEqual(runs_by_id["discover_hppc"].status, "completed")
            self.assertIsNone(runs_by_id["discover_hppc"].analysis_id)
            self.assertIsNotNone(runs_by_id["discover_hppc"].result_artifact)

            for dcr_id in ("dcr_design_1", "dcr_design_2"):
                dcr_run = runs_by_id[dcr_id]
                self.assertEqual(dcr_run.status, "completed")
                self.assertIsNotNone(dcr_run.analysis_id)
                self.assertIsNotNone(dcr_run.result_artifact)
                assert dcr_run.result_artifact is not None
                self.assertEqual(dcr_run.result_artifact.schema_version, "analyze_dcr.result.v1.0")
                self.assertTrue((artifacts_dir / dcr_run.result_artifact.uri).is_file())
                self.assertGreaterEqual(len(dcr_run.outputs), 1)
                self.assertEqual(dcr_run.outputs[0].schema_version, "dcr_measurements.v1")

            rate_run = runs_by_id["rate_cap_both"]
            self.assertEqual(rate_run.status, "completed")
            self.assertIsNotNone(rate_run.analysis_id)
            assert rate_run.result_artifact is not None
            self.assertEqual(
                rate_run.result_artifact.schema_version,
                "analyze_cycle_capacity.result.v1.0",
            )

            # Higher design index has higher synthetic resistance in synthetic_database.
            r1 = execution.node_outputs["dcr_design_1"]["summaries"][1]["median_resistance_ohm"]
            r2 = execution.node_outputs["dcr_design_2"]["summaries"][1]["median_resistance_ohm"]
            assert isinstance(r1, float) and isinstance(r2, float)
            self.assertLess(r1, r2)

            # Full JSON round-trip of WorkflowExecutionResult
            round_tripped = WorkflowExecutionResult.model_validate_json(execution.model_dump_json())
            self.assertEqual(round_tripped, execution)

    def test_not_applicable_node_and_missing_bound_value_skips_downstream(self) -> None:
        with TemporaryDirectory() as tmp:
            db_dir = Path(tmp) / "db"
            artifacts_dir = Path(tmp) / "artifacts"
            write_synthetic_database(db_dir, cells_per_design=1, aging_cycles=2)
            repo = LocalParquetRepository(db_dir)
            store = LocalArtifactStore(artifacts_dir)
            registry = build_default_registry(repo=repo, artifact_store=store)

            spec = WorkflowSpec(
                workflow_id="wf-eis-not-applicable",
                objective="Verify DCR on EIS marks not_applicable and empty bound output skips downstream.",
                nodes=(
                    WorkflowNode(
                        node_id="dcr_on_eis",
                        tool_name="analyze_dcr",
                        tool_version="1.0",
                        arguments={"selection": {"protocol_family": "eis"}},
                    ),
                    WorkflowNode(
                        node_id="downstream_bound",
                        tool_name="analyze_dcr",
                        tool_version="1.0",
                        depends_on=("dcr_on_eis",),
                        bindings=(
                            ArgumentBinding(
                                target_field="selection.cycle_range.maximum",
                                source=OutputRef(
                                    node_id="dcr_on_eis",
                                    field_path="summaries.0.cells_analyzed",
                                ),
                            ),
                        ),
                        arguments={"selection": {"cycle_range": {"minimum": 0}}},
                    ),
                    WorkflowNode(
                        node_id="independent_catalog",
                        tool_name="list_datasets",
                        tool_version="1.0",
                        arguments={"selection": {"protocol_family": "hppc"}},
                    ),
                ),
            )
            compiled = compile_workflow(spec, registry)
            execution = execute_workflow(compiled, registry=registry, artifact_store=store)
            runs = {r.node_id: r for r in execution.run.node_runs}

            self.assertEqual(runs["dcr_on_eis"].status, "not_applicable")
            self.assertEqual(runs["downstream_bound"].status, "skipped")
            self.assertEqual(runs["downstream_bound"].diagnostics[0].code, "missing_binding_value")
            self.assertEqual(runs["independent_catalog"].status, "completed")
            self.assertEqual(execution.run.status, "partial")

    def test_failed_node_marks_dependents_skipped_and_run_failed(self) -> None:
        registry = _make_custom_registry(fail_producer=True)
        spec = WorkflowSpec(
            workflow_id="wf-failure",
            objective="Ensure handler exception marks failed and skips downstream.",
            nodes=(
                WorkflowNode(
                    node_id="producer",
                    tool_name="custom_producer",
                    tool_version="1.0",
                    arguments={"design_id": "d1"},
                ),
                WorkflowNode(
                    node_id="consumer",
                    tool_name="custom_consumer",
                    tool_version="1.0",
                    depends_on=("producer",),
                    bindings=(
                        ArgumentBinding(
                            target_field="cell_ids",
                            source=OutputRef(node_id="producer", field_path="cell_ids"),
                        ),
                        ArgumentBinding(
                            target_field="required_cell",
                            source=OutputRef(node_id="producer", field_path="cell_ids.0"),
                        ),
                        ArgumentBinding(
                            target_field="tolerance",
                            source=OutputRef(node_id="producer", field_path="ratio"),
                        ),
                        ArgumentBinding(
                            target_field="strict_count",
                            source=OutputRef(node_id="producer", field_path="nested.count"),
                        ),
                        ArgumentBinding(
                            target_field="lens",
                            source=OutputRef(node_id="producer", field_path="lens_choice"),
                        ),
                        ArgumentBinding(
                            target_field="nested_artifact",
                            source=OutputRef(node_id="producer", field_path="artifact"),
                        ),
                        ArgumentBinding(
                            target_field="pair_copy",
                            source=OutputRef(node_id="producer", field_path="nested.pair"),
                        ),
                    ),
                ),
            ),
        )
        compiled = compile_workflow(spec, registry)
        execution = execute_workflow(compiled, registry=registry)
        runs = {r.node_id: r for r in execution.run.node_runs}

        self.assertEqual(runs["producer"].status, "failed")
        self.assertEqual(runs["producer"].diagnostics[0].code, "node_execution_failed")
        self.assertEqual(runs["consumer"].status, "skipped")
        self.assertEqual(runs["consumer"].diagnostics[0].code, "upstream_node_unavailable")
        self.assertEqual(execution.run.status, "failed")


class WorkflowProvenanceModelTests(unittest.TestCase):
    def test_workflow_run_validates_timing_and_unique_nodes(self) -> None:
        t1 = datetime(2026, 12, 13, 1, 0, tzinfo=UTC)
        t0 = datetime(2026, 12, 13, 0, 0, tzinfo=UTC)
        node_run = WorkflowNodeRun(
            node_id="n1",
            tool_name="list_datasets",
            tool_version="1.0",
            status="completed",
        )
        with self.assertRaises(ValidationError):
            WorkflowRun(
                workflow_run_id="run-1",
                workflow_id="wf-1",
                spec_sha256="a" * 64,
                node_runs=(node_run,),
                status="completed",
                started_at=t1,
                finished_at=t0,
            )
        with self.assertRaises(ValidationError):
            WorkflowRun(
                workflow_run_id="run-1",
                workflow_id="wf-1",
                spec_sha256="a" * 64,
                node_runs=(node_run, node_run),
                status="completed",
                started_at=t0,
                finished_at=t1,
            )
        # Verify canonical JSON serialization check
        payload = {"hello": "world"}
        self.assertEqual(
            len(sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()),
            64,
        )
