"""Common provenance for model execution across transports."""

import platform
from datetime import UTC, datetime
from importlib.metadata import version
from uuid import uuid4

from battery.domain.dataset import DatasetRef
from battery.domain.provenance import (
    AnalysisProvenance,
    canonical_config_sha256,
    serialize_resolved_config,
)
from battery.tools.schemas import ToolRequest


def model_provenance(
    request: ToolRequest, name: str, revision: str, datasets: tuple[DatasetRef, ...] = ()
) -> AnalysisProvenance:
    config, digest = serialize_resolved_config(request)
    env = {p: version(p) for p in ("numpy", "scipy", "pybamm", "pybammsolvers", "casadi", "polars")}
    env["python"] = platform.python_version()
    return AnalysisProvenance(
        analysis_id=uuid4().hex,
        tool_name=name,
        tool_version="1.0",
        method_name=name,
        method_version="1.0",
        code_revision=revision,
        input_datasets=datasets,
        resolved_config=config,
        resolved_config_sha256=digest,
        environment_sha256=canonical_config_sha256(env),
        executed_at=datetime.now(UTC),
    )
