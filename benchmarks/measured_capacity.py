"""Verify the rate lens against Faraday Maccor capacity counters."""

import argparse
import json
from math import isclose
from pathlib import Path

from battery.data.adapters.bda import FARADAY_RATE_SHA256, RELEASE_DOI
from battery.data.adapters.parquet import LocalParquetRepository
from battery.domain.dataset import DatasetRef
from battery.tools.handlers import analyze_cycle_capacity
from battery.tools.schemas import CapacityRequest, CapacityResult, CycleRange, DatasetSelection

# End-of-discharge counters in raw steps 7, 12, 17, 22.
DISCHARGE_REFERENCE_AH = (4.99776, 4.92397, 4.92974, 4.92260)
CHARGE_REFERENCE_AH = 5.01328  # Cycle 2, end of CV charge in step 10.
ABSOLUTE_TOLERANCE_AH = 0.001


def run_gate(catalog: Path, *, code_revision: str) -> CapacityResult:
    """Check complete discharges from the pinned experimental revision."""
    repo = LocalParquetRepository(catalog)
    dataset = repo.get_dataset("bda-faraday-rate", 2)
    repo.verify_dataset(dataset)
    manifest = json.loads((catalog / "sources.json").read_text(encoding="utf-8"))
    if manifest["release_doi"] != RELEASE_DOI or not any(
        source["dataset_id"] == dataset.dataset_id
        and source["dataset_revision"] == dataset.revision
        and source["source_sha256"] == FARADAY_RATE_SHA256
        and source["output_sha256"] == dataset.storage.content_sha256
        for source in manifest["datasets"]
    ):
        raise ValueError("Catalog does not match the pinned Faraday release")

    result = analyze_cycle_capacity(
        CapacityRequest(
            lens="rate_capability",
            selection=DatasetSelection(
                test_run_ids=("bda-faraday-rate-run",),
                origin="experimental",
                cycle_range=CycleRange(minimum=2, maximum=5),
            ),
            nominal_capacity_ah=5.0,  # Recorded in the raw Maccor header.
        ),
        repo=repo,
        code_revision=code_revision,
    )
    verify_faraday_capacity(result, dataset=dataset)
    return result


def verify_faraday_capacity(result: CapacityResult, *, dataset: DatasetRef) -> None:
    """Compare the result to independent Maccor counters for Faraday revision 2."""
    if result.status != "success" or result.provenance.input_datasets != (dataset,):
        raise ValueError("Expected a successful analysis of the pinned Faraday revision")
    if [cycle.segment.cycle_index for cycle in result.cycles] != [2, 3, 4, 5]:
        raise ValueError("Expected source cycles 2 through 5 in order")
    for cycle, reference_ah, rate in zip(
        result.cycles, DISCHARGE_REFERENCE_AH, (0.1, 0.5, 1.0, 1.5), strict=True
    ):
        observed_ah = cycle.metrics.discharge_capacity_ah
        observed_rate = cycle.metrics.discharge_c_rate
        if (
            not cycle.usable
            or observed_ah is None
            or not isclose(observed_ah, reference_ah, rel_tol=0.0, abs_tol=ABSOLUTE_TOLERANCE_AH)
            or observed_rate is None
            or not isclose(observed_rate, rate, rel_tol=0.0, abs_tol=0.0001)
        ):
            raise ValueError(f"Faraday cycle {cycle.segment.cycle_index} failed its rate reference")

    first, *_, last = result.cycles
    charge_ah = first.metrics.charge_capacity_ah
    if charge_ah is None or not isclose(
        charge_ah, CHARGE_REFERENCE_AH, rel_tol=0.0, abs_tol=ABSOLUTE_TOLERANCE_AH
    ):
        raise ValueError("Faraday cycle 2 failed its charge reference")
    if last.metrics.charge_capacity_ah is not None or tuple(
        warning.code for warning in last.metrics.diagnostics
    ) != ("missing_charge",):
        raise ValueError("Faraday cycle 5 should retain its discharge and diagnose missing charge")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Catalog produced by examples.bda_starter")
    parser.add_argument(
        "--code-revision", required=True, help="Git revision of the code under test"
    )
    args = parser.parse_args()
    print(run_gate(args.catalog, code_revision=args.code_revision).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
