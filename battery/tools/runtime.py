"""Application entry point: capture execution identity and register concrete handlers."""

import platform
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from battery.data.artifacts import ArtifactStore
from battery.data.repository import BatteryRepository
from battery.domain.base import DomainModel
from battery.domain.provenance import ExecutionContext
from battery.tools.capabilities import DCR_CAPABILITY
from battery.tools.handlers import analyze_dcr
from battery.tools.registry import RegisteredTool, ToolRegistry
from battery.tools.schemas import DCRRequest, DCRResult

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_ENVIRONMENT_PACKAGES = ("battery-research", "polars", "pydantic")


def _installed_version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "not-installed"


def current_code_revision() -> str:
    """Return the Git commit, marked dirty when tracked files differ, or the package version."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_PACKAGE_ROOT,
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=_PACKAGE_ROOT,
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return f"battery-research=={_installed_version('battery-research')}"
    return f"{commit}-dirty" if dirty else commit


def environment_sha256() -> str:
    """Digest the interpreter, platform, and the scientific dependency versions."""
    parts = [
        f"python={platform.python_version()}",
        f"implementation={platform.python_implementation()}",
        f"platform={platform.system()}-{platform.machine()}",
        *(f"{name}={_installed_version(name)}" for name in _ENVIRONMENT_PACKAGES),
    ]
    return sha256("\n".join(parts).encode("utf-8")).hexdigest()


def capture_execution_context() -> ExecutionContext:
    """Create a fresh execution identity at the moment of invocation."""
    return ExecutionContext(
        analysis_id=str(uuid4()),
        code_revision=current_code_revision(),
        environment_sha256=environment_sha256(),
        executed_at=datetime.now(UTC),
    )


def build_registry(
    *,
    repo: BatteryRepository,
    artifact_store: ArtifactStore | None = None,
    context_factory: Callable[[], ExecutionContext] = capture_execution_context,
) -> ToolRegistry:
    """Register every concrete handler with its storage dependencies bound."""

    def invoke_dcr(request: DomainModel) -> DomainModel:
        if not isinstance(request, DCRRequest):
            raise TypeError(f"analyze_dcr expects DCRRequest, got {type(request).__name__}")
        return analyze_dcr(
            request, repo=repo, context=context_factory(), artifact_store=artifact_store
        )

    registry = ToolRegistry()
    registry.register(
        RegisteredTool(
            capability=DCR_CAPABILITY,
            request_type=DCRRequest,
            result_type=DCRResult,
            invoke=invoke_dcr,
        )
    )
    return registry
