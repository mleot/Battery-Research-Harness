"""Unit tests for the measured BDA DCR gate's catalog and digest validation."""

import json
import unittest
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from battery.data.adapters.parquet import ParquetCatalog
from battery.data.validation import CYCLING_SCHEMA_VERSION
from battery.domain.dataset import DatasetRef, DatasetSource, DatasetStorage
from battery.domain.protocol import Protocol, TestRun
from benchmarks.measured_dcr import FZJ_HPPC_SHA256, run_gate, verify_pinned_source
from examples.bda_starter import RELEASE_DOI


def _write_minimal_catalog(
    root: Path,
    *,
    dataset_id: str = "bda-fzj-hppc",
    revision: int = 1,
    release_doi: str = RELEASE_DOI,
    source_sha256: str = FZJ_HPPC_SHA256,
    override_output_sha256: str | None = None,
    include_source_entry: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    parquet_path = root / "hppc" / f"{dataset_id}.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        {
            "test_time_second": [0.0, 1.0, 2.0, 3.0],
            "voltage_volt": [3.75, 3.75, 3.70, 3.69],
            "current_ampere": [0.0, 0.0, -5.0, -5.0],
        }
    )
    frame.write_parquet(parquet_path, compression="zstd")
    with parquet_path.open("rb") as handle:
        output_sha256 = file_digest(handle, "sha256").hexdigest()

    protocol = Protocol(
        protocol_id=dataset_id,
        revision=1,
        name="FZJ hppc",
        family="hppc",
        target_temperature_c=25.0,
        procedure_ref="tests/test_measured_dcr.py",
    )
    run = TestRun(
        run_id=f"{dataset_id}-run",
        protocol_id=protocol.protocol_id,
        protocol_revision=protocol.revision,
        status="unknown",
    )
    dataset = DatasetRef(
        dataset_id=dataset_id,
        revision=revision,
        modality="cycling",
        origin="experimental",
        source=DatasetSource(
            test_run_id=run.run_id,
            protocol_id=protocol.protocol_id,
            protocol_revision=protocol.revision,
        ),
        storage=DatasetStorage(
            uri=f"hppc/{dataset_id}.parquet",
            content_sha256=output_sha256,
            schema_version=CYCLING_SCHEMA_VERSION,
            row_count=frame.height,
        ),
    )
    catalog = ParquetCatalog(protocols=(protocol,), test_runs=(run,), datasets=(dataset,))
    (root / "catalog.json").write_text(catalog.model_dump_json(indent=2), encoding="utf-8")

    datasets_manifest = (
        [
            {
                "dataset_id": dataset_id,
                "dataset_revision": revision,
                "source_sha256": source_sha256,
                "output_sha256": override_output_sha256 or output_sha256,
            }
        ]
        if include_source_entry
        else []
    )
    (root / "sources.json").write_text(
        json.dumps({"release_doi": release_doi, "datasets": datasets_manifest}),
        encoding="utf-8",
    )
    return root


class MeasuredDCRGateValidationTests(unittest.TestCase):
    def test_verify_pinned_source_accepts_matching_catalog_and_digests(self) -> None:
        with TemporaryDirectory() as tmp:
            catalog_dir = _write_minimal_catalog(Path(tmp) / "catalog")
            _, dataset = verify_pinned_source(
                catalog_dir,
                dataset_id="bda-fzj-hppc",
                revision=1,
                expected_source_sha256=FZJ_HPPC_SHA256,
            )
            self.assertEqual(dataset.dataset_id, "bda-fzj-hppc")

    def test_verify_pinned_source_rejects_mismatched_doi_or_digests(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            bad_doi = _write_minimal_catalog(base / "bad_doi", release_doi="10.5281/zenodo.0")
            with self.assertRaises(ValueError):
                verify_pinned_source(
                    bad_doi,
                    dataset_id="bda-fzj-hppc",
                    revision=1,
                    expected_source_sha256=FZJ_HPPC_SHA256,
                )

            bad_source = _write_minimal_catalog(base / "bad_source", source_sha256="0" * 64)
            with self.assertRaises(ValueError):
                verify_pinned_source(
                    bad_source,
                    dataset_id="bda-fzj-hppc",
                    revision=1,
                    expected_source_sha256=FZJ_HPPC_SHA256,
                )

            bad_output = _write_minimal_catalog(
                base / "bad_output", override_output_sha256="f" * 64
            )
            with self.assertRaises(ValueError):
                verify_pinned_source(
                    bad_output,
                    dataset_id="bda-fzj-hppc",
                    revision=1,
                    expected_source_sha256=FZJ_HPPC_SHA256,
                )

            missing_entry = _write_minimal_catalog(
                base / "missing_entry", include_source_entry=False
            )
            with self.assertRaises(ValueError):
                verify_pinned_source(
                    missing_entry,
                    dataset_id="bda-fzj-hppc",
                    revision=1,
                    expected_source_sha256=FZJ_HPPC_SHA256,
                )

    def test_run_gate_rejects_tampered_parquet_artifact_and_missing_sintef(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            catalog_dir = _write_minimal_catalog(base / "tampered")
            parquet_path = catalog_dir / "hppc" / "bda-fzj-hppc.parquet"
            # Tamper with Parquet bytes so verify_dataset fails on content_sha256
            pl.DataFrame(
                {
                    "test_time_second": [0.0, 1.0],
                    "voltage_volt": [3.5, 3.5],
                    "current_ampere": [0.0, 0.0],
                }
            ).write_parquet(parquet_path)
            with self.assertRaises(ValueError):
                run_gate(catalog_dir, code_revision="test")

            # Requiring SINTEF DCIR fails with KeyError when the catalog only has FZJ HPPC
            fzj_only = _write_minimal_catalog(base / "fzj_only")
            with self.assertRaises(ValueError):
                run_gate(fzj_only, code_revision="test", require_sintef_dcir=True)


if __name__ == "__main__":
    unittest.main()
