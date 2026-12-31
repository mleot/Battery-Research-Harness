"""Default runtime wiring of registered scientific and discovery tool handlers."""

from battery.data.repository import ArtifactStore, BatteryRepository, RemoteDatasetSource
from battery.tools.capabilities import (
    CYCLE_CAPACITY_CAPABILITY,
    DCR_TOOL_CAPABILITY,
    LIST_DATASETS_CAPABILITY,
    PREPARE_DATASET_CAPABILITY,
    ToolCapability,
)
from battery.tools.handlers import (
    analyze_cycle_capacity,
    analyze_dcr,
    list_datasets,
    prepare_dataset,
)
from battery.tools.registry import RegisteredTool, ToolRegistry
from battery.tools.research import ResearchRequest, ResearchResult, research
from battery.tools.schemas import (
    CapacityRequest,
    CapacityResult,
    DatasetCatalogRequest,
    DatasetCatalogResult,
    DCRRequest,
    DCRResult,
    PrepareDatasetRequest,
    PrepareDatasetResult,
)


def build_default_registry(
    *,
    repo: BatteryRepository,
    artifact_store: ArtifactStore | None = None,
    code_revision: str = "0.1.0",
    remote: RemoteDatasetSource | None = None,
    modeling: bool = False,
) -> ToolRegistry:
    """Create a ToolRegistry wired to the default discovery and analysis handlers."""
    registry = ToolRegistry()
    registry.register(
        RegisteredTool(
            capability=LIST_DATASETS_CAPABILITY,
            request_type=DatasetCatalogRequest,
            result_type=DatasetCatalogResult,
            handler=lambda request: list_datasets(request, repo=repo, remote=remote),
        )
    )
    registry.register(
        RegisteredTool(
            capability=DCR_TOOL_CAPABILITY,
            request_type=DCRRequest,
            result_type=DCRResult,
            handler=lambda request: analyze_dcr(
                request,
                repo=repo,
                artifact_store=artifact_store,
                code_revision=code_revision,
            ),
        )
    )
    registry.register(
        RegisteredTool(
            capability=CYCLE_CAPACITY_CAPABILITY,
            request_type=CapacityRequest,
            result_type=CapacityResult,
            handler=lambda request: analyze_cycle_capacity(
                request, repo=repo, code_revision=code_revision, remote=remote
            ),
        )
    )
    registry.register(
        RegisteredTool(
            capability=PREPARE_DATASET_CAPABILITY,
            request_type=PrepareDatasetRequest,
            result_type=PrepareDatasetResult,
            handler=lambda request: prepare_dataset(request, repo=repo, remote=remote),
        )
    )
    registry.register(
        RegisteredTool(
            capability=ToolCapability(
                name="research",
                version="1.0",
                description="List papers and method provenance or resolve an exact ID with linked evidence.",
                accepted_modalities=(),
                produces=("research_catalog",),
            ),
            request_type=ResearchRequest,
            result_type=ResearchResult,
            handler=lambda request: research(request.id),
        )
    )
    if modeling:
        from battery.tools.modeling import register_modeling

        register_modeling(registry, repo=repo, store=artifact_store, code_revision=code_revision)
    return registry
