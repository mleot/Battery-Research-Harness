"""Train on nine HNEI cells, select on two and score on three untouched cells."""

import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import scipy
import torch

from battery.ml import balancing
from battery.ml import cell_holdout as study
from battery.tools.citations import balance_sources, citation_records

SOURCE = "https://zenodo.org/records/18646655/files/HNEI.zip"
DIGEST = "622e80d1530ce8979ee629586ea477eb205da82d5ec643dccc2977c5ffcff11f"
PREFIX = "HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_"
IDS = "abcdefgjlnopst"


class _Plain(pickle.Unpickler):
    """The pinned release needs only built-in containers and scalars."""

    def find_class(self, module: str, name: str) -> object:
        raise ValueError("no class or function references permitted")


def verified(path: Path) -> ZipFile:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("wrong HNEI.zip digest")
    if sorted(study.TRAIN + study.VALIDATION + study.TEST) != list(IDS):
        raise ValueError("incomplete or overlapping split")
    return ZipFile(io.BytesIO(raw))


def read_cell(archive: ZipFile, label: str, audit: list[dict]) -> np.ndarray:
    cell_id = PREFIX + label
    payload = _Plain(io.BytesIO(archive.read(f"HNEI/{cell_id}.pkl"))).load()
    if payload["cell_id"] != cell_id or payload["nominal_capacity_in_Ah"] != 2.8:
        raise ValueError("unexpected HNEI identity or capacity")
    wanted = [r for r in payload["cycle_data"] if r["cycle_number"] in study.CYCLES]
    if tuple(r["cycle_number"] for r in wanted) != study.CYCLES:
        raise ValueError("missing, repeated or unordered cycles")
    curves = []
    for r in wanted:
        w = study.discharge_window(
            np.array(r["time_in_s"]), np.array(r["current_in_A"]), np.array(r["voltage_in_V"])
        )
        curves.append(w.voltage_v)
        audit.append(
            dict(
                cell=label,
                cycle=r["cycle_number"],
                start=w.start,
                stop=w.stop,
                min_current_a=w.min_current_a,
                max_current_a=w.max_current_a,
                max_gap_s=w.max_gap_s,
                first_discharge_ah=r["discharge_capacity_in_Ah"][w.start],
            )
        )
    return np.stack(curves)


def read_split(
    archive: ZipFile, ids: str, seen: set[bytes], audit: list[dict]
) -> dict[str, np.ndarray]:
    rows = {}
    for label in ids:
        try:
            curves = read_cell(archive, label, audit)
        except ValueError as exc:
            raise ValueError(f"invalid cell {label}: {exc}") from exc
        for curve in curves:
            key = curve.tobytes()
            if key in seen:
                raise ValueError(f"duplicate discharge curve in cell {label}")
            seen.add(key)
        rows[label] = curves
    return rows


def experiment(archive: ZipFile, out: Path) -> dict:
    seen = set()
    audit = []
    train = read_split(archive, study.TRAIN, seen, audit)
    mean = study.cohort(train, study.TRAIN).mean(axis=0)
    coefficients = study.circuit(mean)
    predictions = {
        "mean": mean,
        "circuit": study.basis(study.features(study.CYCLES)) @ coefficients,
    }
    fits = []
    weights = {}
    for arm in study.ARMS:
        ensemble = []
        for seed in study.SEEDS:
            model = study.fit(train, arm, seed)
            ensemble.append(model.predict())
            fits.append(
                dict(
                    citations=citation_records(
                        "cell-holdout",
                        *balance_sources(arm, {"data": 1, "circuit": int(arm != "data")}),
                    ),
                    method=arm,
                    seed=seed,
                    history=model.history,
                )
            )
            weights.update({f"{arm}.{seed}.{k}": v for k, v in model.weights.items()})
        predictions[arm] = np.mean(ensemble, axis=0)
        print(f"Frozen {arm}", flush=True)
    np.savez_compressed(out / "weights.npz", **weights)
    validation = read_split(archive, study.VALIDATION, seen, audit)
    selected, validation_scores = study.select(predictions, validation)
    frozen = dict(
        selected=selected,
        validation=validation_scores,
        weights_sha256=hashlib.sha256((out / "weights.npz").read_bytes()).hexdigest(),
        predictions_v={m: p.tolist() for m, p in predictions.items()},
    )
    (out / "frozen.json").write_text(json.dumps(frozen, allow_nan=False))
    print(f"Selected {selected} on validation", flush=True)
    # No test labels are decoded until policy choice, weights and predictions are saved.
    test = read_split(archive, study.TEST, seen, audit)
    results = {
        arm: study.score(predictions[arm], test, study.TEST)
        for arm in dict.fromkeys(("mean", "circuit", "data", "fixed", selected))
    }
    return dict(
        **frozen,
        version=1,
        windows=audit,
        source=SOURCE,
        sha256=DIGEST,
        prefix=PREFIX,
        splits=dict(
            train=list(study.TRAIN), validation=list(study.VALIDATION), test=list(study.TEST)
        ),
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
        code={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(study.__file__), Path(balancing.__file__))
        },
        time_s=study.TIMES.tolist(),
        cycles=study.CYCLES,
        steps=study.STEPS,
        seeds=study.SEEDS,
        discharge_a=study.RATE_A,
        tau_s=study.TAU_S,
        coefficients=coefficients.tolist(),
        fits=fits,
        test=results,
        observed_v={k: v.tolist() for k, v in test.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with verified(args.archive) as archive:
        args.out.mkdir(parents=True)
        report = experiment(archive, args.out)
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    for key, row in report["test"].items():
        print(key, row["mean_rmse_mv"])


if __name__ == "__main__":
    main()
