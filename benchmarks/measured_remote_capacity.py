"""Exercise cold BDA preparation and offline capacity reuse through MCP dispatch."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from battery.data.adapters.bda import FARADAY_RATE_SHA256, BdaFaradaySource
from battery.data.adapters.parquet import LocalParquetRepository
from battery.tools.mcp_server import call_mcp_tool
from battery.tools.runtime import build_default_registry
from battery.tools.schemas import CapacityResult, DatasetCatalogResult, PrepareDatasetResult
from benchmarks.measured_capacity import verify_faraday_capacity
from examples.synthetic_cycling import write_synthetic_dataset


def _blocked_download(url: str, destination: Path) -> None:
    raise AssertionError("Offline capacity unexpectedly invoked the BDA downloader")


def run_gate(root: Path, *, code_revision: str) -> CapacityResult:
    """Download via capacity, verify the measured reference, and replay with no downloader."""
    local = root / "local"
    cache = root / "cache"
    dataset = write_synthetic_dataset(local)
    repo = LocalParquetRepository(local)
    source = BdaFaradaySource(cache)
    online = build_default_registry(repo=repo, remote=source, code_revision=code_revision)
    catalog = DatasetCatalogResult.model_validate(call_mcp_tool(online, "list_datasets", {}))
    local_entry, remote_entry = catalog.datasets
    if local_entry.dataset != dataset or remote_entry.dataset != source.dataset or cache.exists():
        raise ValueError("Expected local and remote discovery without cache creation")
    key = {"dataset_id": source.dataset.dataset_id, "revision": source.dataset.revision}
    request = {
        "lens": "rate_capability",
        "dataset": key,
        "selection": {"cycle_range": {"minimum": 2, "maximum": 5}},
        "nominal_capacity_ah": 5.0,
    }
    cold = CapacityResult.model_validate(call_mcp_tool(online, "analyze_cycle_capacity", request))
    if cold.status != "success":
        raise ValueError(f"Cold capacity failed with diagnostics {cold.diagnostics}")
    (resolved,) = cold.provenance.input_datasets
    if (
        resolved.source.upstream is None
        or resolved.source.upstream.content_sha256 != FARADAY_RATE_SHA256
    ):
        raise ValueError("Capacity provenance lost the pinned BDA source digest")
    verify_faraday_capacity(cold, dataset=resolved)

    offline_source = BdaFaradaySource(cache, download=_blocked_download)
    offline = build_default_registry(repo=repo, remote=offline_source, code_revision=code_revision)
    prepared = PrepareDatasetResult.model_validate(call_mcp_tool(offline, "prepare_dataset", key))
    if prepared.status != "ready" or prepared.dataset != resolved:
        raise ValueError("Offline preparation did not reuse the identical verified revision")
    warm = CapacityResult.model_validate(call_mcp_tool(offline, "analyze_cycle_capacity", request))
    verify_faraday_capacity(warm, dataset=resolved)
    if warm.cycles != cold.cycles:
        raise ValueError("Offline result differed from cold measured capacity")
    return warm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--code-revision", required=True, help="Git revision of the code under test"
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="measured-remote-capacity-") as root:
        result = run_gate(Path(root), code_revision=args.code_revision)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
