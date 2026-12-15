"""Verify DCR against the pinned Battery Data Alliance HPPC and DCIR measurements."""

import argparse
import json
from math import isclose
from pathlib import Path

from battery.data.adapters.parquet import LocalParquetRepository
from battery.domain.dataset import DatasetRef
from battery.science.resistance import DCREstimate, DCRSpec, DCRUnavailable, calculate_dcr
from battery.science.segmentation import SegmentationSpec, detect_pulses
from battery.tools.handlers import analyze_dcr
from battery.tools.schemas import DatasetSelection, DCRRequest, DCRResult
from examples.bda_starter import RELEASE_DOI

FZJ_HPPC_SHA256 = "ca25e0eb233c0af6447dc3c794419b80a258a333d08eddd384a4d95f0b15f8dd"
SINTEF_DCIR_SHA256 = "c861d5a5baf2a1f1c11a87c416697ad268f2ce2bae46af229ac30f56f0441b3b"

FZJ_PULSE20_5S_REFERENCE_OHM = 0.02249007500608493
FZJ_MEDIANS_OHM = {
    0.1: (6, 23, 0.01746231703395166),
    1.0: (6, 23, 0.0195163406551773),
    5.0: (6, 23, 0.023300656469384853),
    10.0: (4, 25, 0.027211589932147867),
}
SINTEF_MEDIANS_OHM = {
    0.1: (114, 22, 0.0039004753941826883),
    1.0: (114, 22, 0.004188277856331536),
    5.0: (113, 23, 0.00501760158936456),
    10.0: (113, 23, 0.00560118551696988),
}
ABSOLUTE_TOLERANCE_OHM = 1e-9

MEASURED_DCR_SPEC = DCRSpec(
    measurement_times_s=(0.1, 1.0, 5.0, 10.0),
    baseline_window_s=2.0,
    maximum_interpolation_gap_s=1.5,
)


def verify_pinned_source(
    catalog: Path,
    *,
    dataset_id: str,
    revision: int,
    expected_source_sha256: str,
) -> tuple[LocalParquetRepository, DatasetRef]:
    """Verify dataset integrity and pinned source/output SHA-256 digests in sources.json."""
    repo = LocalParquetRepository(catalog)
    dataset = repo.get_dataset(dataset_id, revision)
    repo.verify_dataset(dataset)
    manifest = json.loads((catalog / "sources.json").read_text(encoding="utf-8"))
    if manifest.get("release_doi") != RELEASE_DOI or not any(
        source.get("dataset_id") == dataset.dataset_id
        and source.get("dataset_revision") == dataset.revision
        and source.get("source_sha256") == expected_source_sha256
        and source.get("output_sha256") == dataset.storage.content_sha256
        for source in manifest.get("datasets", ())
    ):
        raise ValueError(f"Catalog does not match the pinned {dataset_id} BDA release")
    return repo, dataset


def _verify_fzj_hppc(catalog: Path, *, code_revision: str) -> DCRResult:
    repo, dataset = verify_pinned_source(
        catalog,
        dataset_id="bda-fzj-hppc",
        revision=1,
        expected_source_sha256=FZJ_HPPC_SHA256,
    )
    result = analyze_dcr(
        DCRRequest(
            selection=DatasetSelection(
                test_run_ids=("bda-fzj-hppc-run",),
                origin="experimental",
            ),
            method=MEASURED_DCR_SPEC,
        ),
        repo=repo,
        code_revision=code_revision,
    )
    if result.status != "partial" or result.provenance.input_datasets != (dataset,):
        raise ValueError("Expected partial DCR analysis on the pinned FZJ HPPC revision")
    codes = {d.code for d in result.diagnostics}
    if codes != {"truncated_pulse", "unstable_baseline"}:
        raise ValueError(f"Unexpected FZJ HPPC diagnostics: {sorted(codes)}")

    by_time = {s.measurement_time_s: s for s in result.summaries}
    for elapsed_s, (exp_analyzed, exp_excluded, exp_median) in FZJ_MEDIANS_OHM.items():
        summary = by_time.get(elapsed_s)
        if (
            summary is None
            or summary.pulses_analyzed != exp_analyzed
            or summary.pulses_excluded != exp_excluded
            or summary.median_resistance_ohm is None
            or not isclose(
                summary.median_resistance_ohm,
                exp_median,
                rel_tol=0.0,
                abs_tol=ABSOLUTE_TOLERANCE_OHM,
            )
        ):
            raise ValueError(f"FZJ HPPC summary failed reference at {elapsed_s} s")

    # Verify the pinned short 10 s HPPC pulse (#20, 3.62 V CHA pulse) directly.
    full_frame = repo.scan(dataset).collect()
    pulses = detect_pulses(full_frame, dataset=dataset, spec=SegmentationSpec())
    pulse_20 = pulses[19]
    if pulse_20.pulse.segment_id != "bda-fzj-hppc:r1:pulse:20" or pulse_20.baseline is None:
        raise ValueError("Unexpected segment layout for FZJ HPPC pulse #20")
    pulse_df = repo.scan_segment(pulse_20.pulse).collect()
    baseline_df = repo.scan_segment(pulse_20.baseline).collect()
    outcomes = calculate_dcr(
        pulse_df,
        baseline_samples=baseline_df,
        spec=DCRSpec(
            measurement_times_s=(5.0, 10.0),
            baseline_window_s=2.0,
            maximum_interpolation_gap_s=1.5,
        ),
    )
    five_s, ten_s = outcomes
    if (
        not isinstance(five_s, DCREstimate)
        or five_s.quality != "valid"
        or five_s.diagnostics != ()
        or not isclose(
            five_s.resistance_ohm,
            FZJ_PULSE20_5S_REFERENCE_OHM,
            rel_tol=0.0,
            abs_tol=ABSOLUTE_TOLERANCE_OHM,
        )
    ):
        raise ValueError("FZJ HPPC pulse #20 failed its 5 s DCR reference")
    if not isinstance(ten_s, DCRUnavailable) or [d.code for d in ten_s.diagnostics] != [
        "truncated_pulse"
    ]:
        raise ValueError("FZJ HPPC pulse #20 should report truncated_pulse at 10 s")

    return result


def _verify_sintef_dcir(catalog: Path, *, code_revision: str) -> DCRResult:
    repo, dataset = verify_pinned_source(
        catalog,
        dataset_id="bda-sintef-dcir",
        revision=1,
        expected_source_sha256=SINTEF_DCIR_SHA256,
    )
    result = analyze_dcr(
        DCRRequest(
            selection=DatasetSelection(
                test_run_ids=("bda-sintef-dcir-run",),
                origin="experimental",
            ),
            method=MEASURED_DCR_SPEC,
        ),
        repo=repo,
        code_revision=code_revision,
    )
    if result.status != "partial" or result.provenance.input_datasets != (dataset,):
        raise ValueError("Expected partial DCR analysis on the pinned SINTEF DCIR revision")
    codes = {d.code for d in result.diagnostics}
    if codes != {"incomplete_baseline", "truncated_pulse"}:
        raise ValueError(f"Unexpected SINTEF DCIR diagnostics: {sorted(codes)}")

    by_time = {s.measurement_time_s: s for s in result.summaries}
    for elapsed_s, (exp_analyzed, exp_excluded, exp_median) in SINTEF_MEDIANS_OHM.items():
        summary = by_time.get(elapsed_s)
        if (
            summary is None
            or summary.pulses_analyzed != exp_analyzed
            or summary.pulses_excluded != exp_excluded
            or summary.median_resistance_ohm is None
            or not isclose(
                summary.median_resistance_ohm,
                exp_median,
                rel_tol=0.0,
                abs_tol=ABSOLUTE_TOLERANCE_OHM,
            )
        ):
            raise ValueError(f"SINTEF DCIR summary failed reference at {elapsed_s} s")

    return result


def run_gate(
    catalog: Path, *, code_revision: str, require_sintef_dcir: bool = False
) -> tuple[DCRResult, ...]:
    """Verify the pinned FZJ HPPC revision and SINTEF DCIR revision (when present or required)."""
    results = [_verify_fzj_hppc(catalog, code_revision=code_revision)]
    repo = LocalParquetRepository(catalog)
    has_sintef = any(ds.dataset_id == "bda-sintef-dcir" for ds in repo.list_datasets())
    if require_sintef_dcir or has_sintef:
        results.append(_verify_sintef_dcir(catalog, code_revision=code_revision))
    return tuple(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Catalog produced by examples.bda_starter")
    parser.add_argument(
        "--code-revision",
        default="0.1.0",
        help="Git revision of the code under test",
    )
    parser.add_argument(
        "--require-sintef",
        action="store_true",
        help="Fail if bda-sintef-dcir is absent from the catalog",
    )
    args = parser.parse_args()
    results = run_gate(
        args.catalog,
        code_revision=args.code_revision,
        require_sintef_dcir=args.require_sintef,
    )
    print(json.dumps([result.model_dump(mode="json") for result in results], indent=2))


if __name__ == "__main__":
    main()
