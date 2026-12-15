"""Verify domain identities, validation boundaries, and metadata round trips."""

import unittest
from datetime import UTC, datetime
from hashlib import sha256
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from battery.domain.cell import Cell, CellDesign, ElectrodeDesign
from battery.domain.dataset import DatasetRef, DatasetSource, DatasetStorage
from battery.domain.protocol import Protocol, TestRun
from battery.domain.segment import DataSegment


class DomainModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.design = CellDesign(
            design_id="design_003",
            revision=2,
            form_factor="pouch",
            negative_electrode=ElectrodeDesign(material_id="negative", porosity=0.3),
            positive_electrode=ElectrodeDesign(material_id="positive"),
            nominal_capacity_ah=2.5,
            voltage_limits_v=(2.8, 4.2),
        )
        self.cell = Cell(
            cell_id="cell_0182",
            design_id=self.design.design_id,
            design_revision=self.design.revision,
            batch_id="batch_01",
            measured_capacity_ah=2.4,
        )
        self.protocol = Protocol(
            protocol_id="pulse_protocol",
            revision=1,
            name="Pulse resistance",
            family="hppc",
            target_temperature_c=25.0,
            procedure_ref="procedures/pulse-v1",
        )
        self.run = TestRun(
            run_id="run_0941",
            cell_id=self.cell.cell_id,
            protocol_id=self.protocol.protocol_id,
            protocol_revision=self.protocol.revision,
            instrument_id="cycler_a",
            channel_id="channel_1",
            started_at=datetime(2026, 1, 1, 12, tzinfo=UTC),
            status="completed",
            deviations=("Temperature measurement delayed.",),
        )
        self.dataset = DatasetRef(
            dataset_id="ds_00421",
            revision=1,
            modality="cycling",
            origin="experimental",
            source=DatasetSource(
                cell_id=self.cell.cell_id,
                test_run_id=self.run.run_id,
            ),
            storage=DatasetStorage(
                uri="datasets/run_0941.parquet",
                content_sha256=sha256(b"synthetic cycling data").hexdigest(),
                schema_version="cycling.v1",
                row_count=12,
            ),
        )
        self.segment = DataSegment(
            segment_id="pulse_01",
            dataset=self.dataset,
            kind="pulse",
            start_row=8,
            stop_row_exclusive=12,
            cycle_index=0,
        )

    def test_versioned_records_round_trip_through_json(self) -> None:
        for record in (self.design, self.cell, self.protocol, self.run, self.dataset, self.segment):
            with self.subTest(record=type(record).__name__):
                self.assertEqual(type(record).model_validate_json(record.model_dump_json()), record)
        self.assertEqual(self.segment.dataset, self.dataset)
        self.assertIn("DatasetRef", DataSegment.model_json_schema()["$defs"])

    def test_metadata_is_frozen_and_extra_fields_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, "frozen"):
            self.design.negative_electrode.porosity = 0.4
        with self.assertRaisesRegex(ValidationError, "Extra inputs"):
            DatasetRef.model_validate({**self.dataset.model_dump(), "measurements": [1.0]})
        with self.assertRaises(ValidationError):
            Cell.model_validate({**self.cell.model_dump(), "batch_id": "  "})

    def test_design_requires_ordered_finite_limits_and_physical_values(self) -> None:
        for limits in ((4.2, 2.8), (4.2, 4.2), (2.8, float("inf")), (float("nan"), 4.2)):
            with self.subTest(limits=limits), self.assertRaises(ValidationError):
                CellDesign.model_validate({**self.design.model_dump(), "voltage_limits_v": limits})
        for changes in (
            {"porosity": 1.1},
            {"active_mass_fraction": -0.1},
            {"active_area_cm2": 0.0},
            {"thickness_um": -1.0},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                ElectrodeDesign.model_validate({"material_id": "negative", **changes})

    def test_run_timestamps_are_aware_and_consistent_with_status(self) -> None:
        data = self.run.model_dump()
        for changes in (
            {"started_at": "2026-01-01T12:00:00"},
            {"ended_at": "2026-01-01T11:59:59Z"},
            {"status": "running", "ended_at": "2026-01-01T12:01:00Z"},
            {"status": "running", "started_at": None},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                TestRun.model_validate({**data, **changes})
        self.assertIsNone(self.run.ended_at)
        same_instant = TestRun.model_validate({**data, "ended_at": "2026-01-01T04:00:00-08:00"})
        self.assertEqual(same_instant.ended_at, self.run.started_at)

    def test_run_timing_uses_elapsed_order_during_a_repeated_clock_hour(self) -> None:
        zone = ZoneInfo("America/Los_Angeles")
        started = datetime(2026, 11, 1, 1, 50, tzinfo=zone)
        ended = datetime(2026, 11, 1, 1, 10, fold=1, tzinfo=zone)
        data = self.run.model_dump()
        valid = TestRun.model_validate({**data, "started_at": started, "ended_at": ended})
        self.assertEqual(valid.ended_at, ended)
        with self.assertRaisesRegex(ValidationError, "at or after"):
            TestRun.model_validate({**data, "started_at": ended, "ended_at": started})

    def test_dataset_requires_a_revision_hash_and_valid_origin(self) -> None:
        data = self.dataset.model_dump()
        storage = self.dataset.storage.model_dump()
        source = self.dataset.source.model_dump()
        for changes in (
            {"revision": 0},
            {"revision": True},
            {"storage": {**storage, "content_sha256": "1234"}},
            {"storage": {**storage, "content_sha256": self.dataset.storage.content_sha256.upper()}},
            {"storage": {**storage, "row_count": -1}},
            {"storage": {**storage, "row_count": True}},
            {"origin": "simulated"},
            {"source": {**source, "protocol_id": "pulse_protocol"}},
            {"source": {**source, "protocol_revision": 1}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                DatasetRef.model_validate({**data, **changes})
        simulation = DatasetRef.model_validate(
            {
                **data,
                "origin": "simulated",
                "source": {**source, "test_run_id": None},
                "storage": {**storage, "row_count": 0},
            }
        )
        self.assertEqual(simulation.modality, "cycling")

    def test_segments_are_non_empty_and_inside_the_dataset(self) -> None:
        data = self.segment.model_dump()
        for changes in (
            {"start_row": -1},
            {"stop_row_exclusive": self.segment.start_row},
            {"stop_row_exclusive": self.segment.start_row - 1},
            {"stop_row_exclusive": self.dataset.storage.row_count + 1},
            {"cycle_index": -1},
            {
                "dataset": {
                    **self.dataset.model_dump(),
                    "storage": {**self.dataset.storage.model_dump(), "row_count": 0},
                }
            },
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                DataSegment.model_validate({**data, **changes})
        self.assertEqual(self.segment.stop_row_exclusive, self.dataset.storage.row_count)
