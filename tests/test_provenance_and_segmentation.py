"""Verify diagnostics, provenance, run lifecycle, and pulse segment contracts."""

import unittest
from datetime import UTC, datetime

from pydantic import ValidationError

from battery.domain.dataset import DatasetRef, DatasetStorage
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.provenance import (
    AnalysisProvenance,
    AnalysisRun,
    ArtifactRef,
    serialize_resolved_config,
)
from battery.domain.segment import DataSegment
from battery.science.resistance import DCRSpec
from battery.science.segmentation import PulseSegments


def _dataset(dataset_id: str = "ds-1", revision: int = 1, row_count: int = 200) -> DatasetRef:
    return DatasetRef(
        dataset_id=dataset_id,
        revision=revision,
        modality="cycling",
        origin="experimental",
        storage=DatasetStorage(
            uri="cycling.parquet",
            content_sha256="a" * 64,
            schema_version="cycling.v1",
            row_count=row_count,
        ),
    )


class ProvenanceAndSegmentationTests(unittest.TestCase):
    def test_pulse_segments_enforces_dataset_identity_and_order(self) -> None:
        dataset = _dataset()
        other_dataset = _dataset(revision=2)

        baseline = DataSegment(
            segment_id="base", dataset=dataset, kind="rest", start_row=0, stop_row_exclusive=50
        )
        pulse = DataSegment(
            segment_id="pulse", dataset=dataset, kind="pulse", start_row=50, stop_row_exclusive=100
        )
        relax = DataSegment(
            segment_id="relax",
            dataset=dataset,
            kind="relaxation",
            start_row=100,
            stop_row_exclusive=150,
        )
        valid = PulseSegments(baseline=baseline, pulse=pulse, relaxation=relax)
        self.assertEqual(valid.pulse.segment_id, "pulse")

        # Overlapping baseline is rejected.
        with self.assertRaises(ValidationError):
            PulseSegments(
                baseline=DataSegment(
                    segment_id="overlap",
                    dataset=dataset,
                    kind="rest",
                    start_row=0,
                    stop_row_exclusive=51,
                ),
                pulse=pulse,
            )

        # Mismatched dataset revision is rejected.
        with self.assertRaises(ValidationError):
            PulseSegments(
                baseline=DataSegment(
                    segment_id="other",
                    dataset=other_dataset,
                    kind="rest",
                    start_row=0,
                    stop_row_exclusive=50,
                ),
                pulse=pulse,
            )

        # Overlapping relaxation is rejected.
        with self.assertRaises(ValidationError):
            PulseSegments(
                pulse=pulse,
                relaxation=DataSegment(
                    segment_id="early-relax",
                    dataset=dataset,
                    kind="relaxation",
                    start_row=99,
                    stop_row_exclusive=150,
                ),
            )

    def test_analysis_provenance_and_run_invariants(self) -> None:
        payload, digest = serialize_resolved_config(DCRSpec())
        now = datetime(2026, 12, 10, 16, 0, tzinfo=UTC)
        later = datetime(2026, 12, 10, 16, 5, tzinfo=UTC)

        artifact = ArtifactRef(
            artifact_id="art-1",
            media_type="application/parquet",
            uri="results/dcr.parquet",
            content_sha256="b" * 64,
            schema_version="dcr_outcomes.v1",
        )
        provenance = AnalysisProvenance(
            analysis_id="run-1",
            tool_name="analyze_dcr",
            tool_version="1.0.0",
            method_name="dcr",
            method_version="1.0",
            code_revision="abc1234",
            input_datasets=(_dataset(),),
            resolved_config=payload,
            resolved_config_sha256=digest,
            environment_sha256="c" * 64,
            executed_at=now,
        )
        run = AnalysisRun(
            analysis_id="run-1",
            started_at=now,
            finished_at=later,
            status="completed",
            provenance=provenance,
            result_artifacts=(artifact,),
            diagnostics=(
                AnalysisWarning(
                    code="truncated_pulse",
                    severity="warning",
                    message="Pulse ended before 10 s.",
                    affected_ids=("pulse-1",),
                ),
            ),
        )
        self.assertEqual(run.status, "completed")

        # tool_name without tool_version is rejected.
        with self.assertRaises(ValidationError):
            AnalysisProvenance(
                analysis_id="run-2",
                tool_name="analyze_dcr",
                method_name="dcr",
                method_version="1.0",
                code_revision="abc1234",
                resolved_config=payload,
                resolved_config_sha256=digest,
                environment_sha256="c" * 64,
                executed_at=now,
            )

        # Running analysis cannot have finished_at.
        with self.assertRaises(ValidationError):
            AnalysisRun(
                analysis_id="run-1",
                started_at=now,
                finished_at=later,
                status="running",
            )

        # Provenance analysis_id must match AnalysisRun.analysis_id.
        with self.assertRaises(ValidationError):
            AnalysisRun(
                analysis_id="different-id",
                started_at=now,
                finished_at=later,
                status="completed",
                provenance=provenance,
            )

        # Mismatched resolved_config_sha256 is rejected.
        with self.assertRaises(ValidationError):
            AnalysisProvenance(
                analysis_id="run-3",
                method_name="dcr",
                method_version="1.0",
                code_revision="abc1234",
                resolved_config=payload,
                resolved_config_sha256="0" * 64,
                environment_sha256="c" * 64,
                executed_at=now,
            )
