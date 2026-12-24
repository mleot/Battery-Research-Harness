"""Load a local, content-addressed DeepONet for explicit research predictions."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from battery.domain.protocol import ProtocolProgram
from battery.domain.provenance import ArtifactRef
from battery.ml.datasets import MLDatasetManifest
from battery.ml.neural_operators import DeepONet
from battery.ml.training import ModelArtifact, surrogate_response
from battery.simulation.sensitivities import Response


def read_verified(root: Path, ref: ArtifactRef) -> bytes:
    path = (root / ref.uri).resolve()
    if path.parent != root.resolve():
        raise ValueError("expected a local artifact in the run directory")
    data = path.read_bytes()
    if sha256(data).hexdigest() != ref.content_sha256:
        raise ValueError(f"artifact digest mismatch for {ref.artifact_id}")
    return data


@dataclass(frozen=True)
class SavedOperator:
    artifact: ModelArtifact
    manifest: MLDatasetManifest
    model: DeepONet

    def response(self, program: ProtocolProgram) -> Response:
        if program.time_s != self.manifest.simulations[0].experiment.time_s:
            raise ValueError("current sensors must use the training time grid")
        return surrogate_response(
            self.model, np.asarray(program.current_a), np.asarray(program.time_s)
        )


def load_operator(root: Path, ref: ArtifactRef) -> SavedOperator:
    """Verify metadata and numeric weights before use. Never deserialize pickle."""
    artifact = ModelArtifact.model_validate_json(read_verified(root, ref))
    manifest = MLDatasetManifest.model_validate_json(read_verified(root, artifact.dataset_manifest))
    grid = manifest.simulations[0].experiment.time_s
    spec = artifact.spec.model
    if (
        len(manifest.reference) != spec.coordinates
        or len(grid) != spec.sensors
        or any(s.experiment.time_s != grid for s in manifest.simulations)
    ):
        raise ValueError("manifest does not match network inputs")
    with torch.random.fork_rng(devices=[]):
        model = DeepONet(spec, artifact.preprocessing).double()
    with np.load(BytesIO(read_verified(root, artifact.weights)), allow_pickle=False) as weights:
        state = {k: torch.from_numpy(w) for k, w in weights.items()}
        if any(not torch.isfinite(w).all() for w in state.values()):
            raise ValueError("invalid network weights")
        model.load_state_dict(state, strict=True)
    return SavedOperator(artifact, manifest, model.eval())
