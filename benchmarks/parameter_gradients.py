"""Compare voltage and log-parameter Jacobian gradients in the anchored operator."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pybamm
import torch

from battery.ml import anchored, balancing, parameter_gradients
from battery.ml.anchored import (
    OperatorStudy,
    TrainingSet,
    generate_training,
    train_operator,
)
from battery.ml.parameter_gradients import score, summarize
from battery.simulation.parameters import COORDINATES
from battery.tools.citations import balance_sources, citation_records
from benchmarks.state_fit import digest

PIN = Path(__file__).resolve().parents[1] / "docs/evidence/physics-learning-cpu.json"


def verified_training(archive: Path) -> TrainingSet:
    """Use only the numeric training arrays from the previously scored CPU study."""
    if digest(archive) != json.loads(PIN.read_text())["archive_sha256"]:
        raise ValueError("expected the pinned physics-learning CPU archive")
    with ZipFile(archive) as files:
        raw = files.read("training.npz")
        if (
            sha256(raw).hexdigest()
            != json.loads(files.read("manifest.json"))["sha256"]["training.npz"]
        ):
            raise ValueError("changed training arrays")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        return TrainingSet(**dict(data))


def run(
    out: Path,
    archive: Path | None = None,
    *,
    epochs: int = 120,
    record_every: int = 5,
    methods: tuple[str, ...] = ("fixed", "gradnorm", "pcgrad"),
    by_coordinate: bool = False,
    slope_weight: float = 0.04,
) -> dict:
    if (
        not methods
        or len(set(methods)) != len(methods)
        or set(methods).difference(balancing.METHODS)
    ):
        raise ValueError("supply distinct supported balancing methods")
    if type(record_every) is not int or record_every < 1:
        raise ValueError("positive recording interval required")
    if out.exists():
        raise FileExistsError(out)
    spec = OperatorStudy(epochs=epochs, slope_weight=slope_weight)
    data = verified_training(archive) if archive else generate_training(spec)
    out.mkdir(parents=True)
    np.savez_compressed(out / "training.npz", **vars(data))
    models = {}
    trials = {}
    for name in ("voltage_only", *methods):
        history = []
        start = perf_counter()
        enabled = name != "voltage_only"
        model = train_operator(
            data,
            spec,
            derivatives=enabled,
            device="cpu",
            history=history,
            balance_method=name if enabled else "fixed",
            by_coordinate=by_coordinate and enabled,
            record_every=record_every,
        )
        elapsed = perf_counter() - start
        models[name] = model
        weights = out / f"{name}.npz"
        np.savez_compressed(weights, **{k: v.numpy() for k, v in model.state_dict().items()})
        trace = out / f"{name}.json"
        trace.write_text(json.dumps(history, allow_nan=False) + "\n")
        trials[name] = dict(
            citations=citation_records(
                "chen2020", *balance_sources(name, {"voltage": 1, "derivative": int(enabled)})
            ),
            elapsed_s=elapsed,
            weights_sha256=digest(weights),
            trace_sha256=digest(trace),
            samples=len(history),
            gradients=summarize(history),
        )
    report = dict(
        version="1.0",
        spec=spec.model_dump(mode="json"),
        by_coordinate=by_coordinate,
        record_every=record_every,
        coordinates=list(COORDINATES),
        torch=str(torch.__version__),
        numpy=np.__version__,
        pybamm=pybamm.__version__,
        threads=torch.get_num_threads(),
        archive_sha256=digest(archive) if archive else None,
        training_sha256=digest(out / "training.npz"),
        sources={
            m.__name__: digest(Path(m.__file__)) for m in (anchored, balancing, parameter_gradients)
        },
        runner=digest(Path(__file__)),
        trials=trials,
        held_out=score(models, spec, data),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path, help="optional pinned physics-learning-local.zip")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--record-every", type=int, default=5)
    parser.add_argument("--by-coordinate", action="store_true")
    parser.add_argument("--slope-weight", type=float, default=0.04)
    parser.add_argument(
        "--methods", nargs="+", choices=balancing.METHODS, default=("fixed", "gradnorm", "pcgrad")
    )
    torch.set_num_threads(1)
    record = run(**vars(parser.parse_args()))
    print(json.dumps(record["held_out"], indent=2))
