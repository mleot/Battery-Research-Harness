"""Exercise the local catalog and Parquet scans against synthetic data."""

import unittest
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from battery.data.adapters.parquet import LocalParquetRepository, ParquetCatalog
from battery.data.repository import BatteryRepository
from battery.data.validation import (
    CURRENT_COLUMN,
    TIME_COLUMN,
    VOLTAGE_COLUMN,
    validate_cycling_data,
)
from battery.domain.dataset import DatasetRef
from battery.domain.protocol import Protocol, TestRun
from battery.domain.segment import DataSegment
from examples.synthetic_cycling import DATASET_ID, PULSE_START, PULSE_STOP, write_synthetic_dataset


class ParquetRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = Path(self.enterContext(TemporaryDirectory()))
        self.root = temp / "fixture"
        self.dataset = write_synthetic_dataset(self.root)
        self.artifact = self.root / self.dataset.storage.uri
        self.catalog_path = self.root / "catalog.json"
        self.catalog = ParquetCatalog.model_validate_json(self.catalog_path.read_bytes())

    def _write_catalog(self, catalog: ParquetCatalog) -> LocalParquetRepository:
        self.catalog_path.write_text(catalog.model_dump_json(), encoding="utf-8")
        return LocalParquetRepository(self.root)

    def _with_storage(self, **changes: object) -> tuple[LocalParquetRepository, DatasetRef]:
        storage = self.dataset.storage.model_copy(update=changes)
        dataset = self.dataset.model_copy(update={"storage": storage})
        repository = self._write_catalog(self.catalog.model_copy(update={"datasets": (dataset,)}))
        return repository, dataset

    def test_exact_revision_and_lazy_segment(self) -> None:
        local = LocalParquetRepository(self.root)
        repository: BatteryRepository = local
        dataset = repository.get_dataset(DATASET_ID, 1)
        local.verify_dataset(dataset)
        self.assertEqual(dataset.origin, "simulated")
        self.assertEqual(repository.get_cell("synthetic-cell").design_revision, 1)
        self.assertEqual(repository.get_design("synthetic-design", 1).nominal_capacity_ah, 2.5)
        with self.assertRaises(KeyError):
            repository.get_dataset(DATASET_ID, 2)

        segment = DataSegment(
            segment_id="first-pulse",
            dataset=dataset,
            kind="pulse",
            start_row=PULSE_START,
            stop_row_exclusive=PULSE_STOP,
        )
        lazy = repository.scan_segment(segment)
        self.assertIsInstance(lazy, pl.LazyFrame)
        rows = lazy.collect()
        self.assertEqual(rows.shape, (150, 6))
        self.assertEqual(rows[TIME_COLUMN][0], 5.0)
        self.assertEqual(rows[TIME_COLUMN][-1], 19.9)
        self.assertEqual(rows[CURRENT_COLUMN].unique().to_list(), [-1.5])
        self.assertAlmostEqual((3.75 - rows[VOLTAGE_COLUMN][100]) / 1.5, 0.044787084, places=7)

    def test_metadata_links_are_resolved_and_duplicates_are_rejected(self) -> None:
        protocol = Protocol(
            protocol_id="protocol",
            revision=1,
            name="Pulse",
            family="hppc",
            procedure_ref="pulse-v1",
        )
        run = TestRun(
            run_id="run",
            cell_id="synthetic-cell",
            protocol_id="protocol",
            protocol_revision=1,
            instrument_id="cycler",
            channel_id="1",
            started_at=datetime(2026, 1, 1, tzinfo=UTC),
            status="completed",
        )
        experimental = DatasetRef.model_validate(
            {
                **self.dataset.model_dump(),
                "origin": "experimental",
                "source": {**self.dataset.source.model_dump(), "test_run_id": run.run_id},
            }
        )
        catalog = self.catalog.model_copy(
            update={"protocols": (protocol,), "test_runs": (run,), "datasets": (experimental,)}
        )
        repository = self._write_catalog(catalog)
        self.assertEqual(repository.get_protocol("protocol", 1), protocol)
        self.assertEqual(repository.get_test_run("run"), run)
        self.assertEqual(repository.list_datasets(protocol_family="hppc"), (experimental,))

        with self.assertRaisesRegex(ValueError, "missing metadata"):
            self._write_catalog(catalog.model_copy(update={"protocols": ()}))
        with self.assertRaisesRegex(ValueError, "duplicate dataset"):
            self._write_catalog(catalog.model_copy(update={"datasets": (experimental,) * 2}))
        other_protocol = protocol.model_copy(update={"revision": 2})
        conflicting = DatasetRef.model_validate(
            {
                **experimental.model_dump(),
                "source": {
                    **experimental.source.model_dump(),
                    "protocol_id": protocol.protocol_id,
                    "protocol_revision": 2,
                },
            }
        )
        with self.assertRaisesRegex(ValueError, "different protocols"):
            self._write_catalog(
                catalog.model_copy(
                    update={
                        "protocols": (protocol, other_protocol),
                        "datasets": (conflicting,),
                    }
                )
            )

    def test_rejects_spoofed_revision_and_paths_outside_root(self) -> None:
        repository = LocalParquetRepository(self.root)
        altered = self.dataset.model_copy(
            update={"storage": self.dataset.storage.model_copy(update={"row_count": 1})}
        )
        with self.assertRaisesRegex(ValueError, "does not match the catalog"):
            repository.scan(altered)

        outside = self.root.parent / "outside.parquet"
        outside.touch()
        (self.root / "symlink.parquet").symlink_to(outside)
        for location in ("../outside.parquet", str(outside), "symlink.parquet"):
            with self.subTest(location=location):
                repository, dataset = self._with_storage(uri=location)
                with self.assertRaisesRegex(ValueError, "relative to the repository"):
                    repository.scan(dataset)

    def test_integrity_detects_changed_content_and_row_count(self) -> None:
        repository, dataset = self._with_storage(row_count=self.dataset.storage.row_count + 1)
        with self.assertRaisesRegex(ValueError, "row count mismatch"):
            repository.verify_dataset(dataset)

        with self.artifact.open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            repository.verify_dataset(dataset)

    def test_scan_rejects_unknown_cycling_schema_or_missing_channel(self) -> None:
        repository, dataset = self._with_storage(schema_version="cycling.v2")
        with self.assertRaisesRegex(ValueError, "unsupported cycling schema version"):
            repository.scan(dataset)

        data = pl.read_parquet(self.artifact).drop(CURRENT_COLUMN)
        data.write_parquet(self.artifact)
        with self.artifact.open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
        repository, dataset = self._with_storage(content_sha256=digest)
        with self.assertRaisesRegex(ValueError, "missing required cycling columns: current_ampere"):
            repository.scan(dataset)

    def test_cycling_values_preserve_duplicate_times_and_reject_invalid_samples(self) -> None:
        frame = pl.DataFrame(
            {
                TIME_COLUMN: [0.0, 0.0, 0.1],
                VOLTAGE_COLUMN: [3.7, 3.7, 3.6],
                CURRENT_COLUMN: [0.0, 0.0, -1.0],
            }
        )
        self.assertEqual(validate_cycling_data(frame.lazy()), 3)
        self.assertEqual(validate_cycling_data(frame.clear().lazy()), 0)
        cases = (
            (pl.Series(TIME_COLUMN, [0.0, 0.2, 0.1]), "non-decreasing"),
            (pl.Series(TIME_COLUMN, [-0.1, 0.0, 0.1]), "non-negative"),
            (pl.Series(VOLTAGE_COLUMN, [3.7, None, 3.6]), "null or non-finite"),
            (pl.Series(CURRENT_COLUMN, [0.0, float("nan"), -1.0]), "null or non-finite"),
            (pl.Series(CURRENT_COLUMN, [0, 0, -1]), "invalid cycling column types"),
        )
        for column, message in cases:
            with self.subTest(column=column.name, message=message):
                with self.assertRaisesRegex(ValueError, message):
                    validate_cycling_data(frame.with_columns(column).lazy())
