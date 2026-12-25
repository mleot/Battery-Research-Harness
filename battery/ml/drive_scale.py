"""Paired CPU experiments on a frozen whole-cell split of measured M50LT driving."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Annotated, Literal, Self

import numpy as np
import torch
from pydantic import Field, model_validator
from torch import nn

from battery.domain.base import DomainModel
from battery.ml.drive_cycles import INITIAL_STEP_S, DriveCalibration, DriveMeasurement, DriveStart
from battery.ml.measured_dynamics import DEFAULT_SPEC, features
from battery.ml.state_design import FIELDS
from battery.science.voltage import VoltageScore, voltage_residuals_mv
from battery.simulation.calibration import FULL
from battery.simulation.models import SimulationSpec
from battery.simulation.solver import Simulator

LAGS_S = (0.1, 1.0, 5.0)


class Architecture(DomainModel):
    kind: Literal["mlp", "tdnn"]
    width: int = Field(ge=4, le=512, strict=True)
    concentrations: bool = True

    @property
    def name(self) -> str:
        return f"{self.kind}-{self.width}" + ("" if self.concentrations else "-current")


GRID = tuple(Architecture(kind=k, width=w) for k in ("mlp", "tdnn") for w in (32, 192)) + (
    Architecture(kind="tdnn", width=192, concentrations=False),
)


class Recipe(DomainModel):
    architectures: tuple[Architecture, ...] = GRID
    # The CPU generator aliases seeds separated by 2**32.
    seeds: tuple[Annotated[int, Field(strict=True, ge=0, lt=2**32)], ...] = (17, 41, 73, 101, 137)
    updates: int = Field(default=350, gt=0, le=5000, strict=True)
    samples_per_drive: int = Field(default=64, gt=0, le=1024, strict=True)
    learning_rate: float = Field(default=0.002, gt=0, le=0.1)
    weight_decay: float = Field(default=0.01, ge=0)
    output_scale_mv: float = Field(default=20, gt=0)
    target_reduction: float = Field(default=0.1, gt=0, lt=1)

    @model_validator(mode="after")
    def _paired(self) -> Self:
        if not self.architectures or len(set(self.architectures)) != len(self.architectures):
            raise ValueError("expected distinct model specifications")
        if len(set(self.seeds)) != len(self.seeds) or len(self.seeds) < 2:
            raise ValueError("expected at least two distinct nonnegative seeds")
        return self


@dataclass(frozen=True)
class Physics:
    drive: DriveStart
    voltage_v: np.ndarray
    current_features: np.ndarray
    concentrations: np.ndarray


def simulate(drive: DriveStart) -> Physics:
    """No measured voltage, inferred SOC or held-cell calibration enters the solver."""
    spec = SimulationSpec(
        experiment=drive.program, initial_soc=FULL, requested_fields=("Voltage [V]", *FIELDS)
    )
    result = Simulator(
        spec, temperature_k=drive.ambient_c + 273.15, initial_step_s=INITIAL_STEP_S
    ).solve()
    fields = np.column_stack([result.fields[name] for name in FIELDS])
    return Physics(drive, result.voltage_v, features(drive.program, DEFAULT_SPEC), fields)


def design(physics: Physics, architecture: Architecture) -> np.ndarray:
    """Use physical lags, not knot indices. Clamp prehistory to the initial sample."""
    t = np.asarray(physics.drive.program.time_s)
    x = physics.current_features
    if architecture.concentrations:
        x = np.column_stack([x, physics.concentrations])
    if architecture.kind == "mlp":
        return x
    delayed = [np.column_stack([np.interp(t - lag, t, col) for col in x.T]) for lag in LAGS_S]
    return np.column_stack([x, *delayed])


@dataclass(frozen=True)
class Training:
    physical: tuple[Physics, ...]
    residual_mv: np.ndarray

    def __post_init__(self) -> None:
        _validate_split(tuple(row.drive for row in self.physical))
        n = len(self.physical[0].drive.program.time_s)
        if self.residual_mv.shape != (4, n) or not np.isfinite(self.residual_mv).all():
            raise ValueError("expected finite train-only residuals aligned with all four profiles")


def _validate_split(drives: tuple[DriveStart, ...]) -> None:
    if len(drives) != 4 or {s.cell for s in drives} != {"NMC063"}:
        raise ValueError("train exclusively on four NMC063 drives")
    if (
        len({s.source_sha256 for s in drives}) != 4
        or len({s.program.protocol_id for s in drives}) != 4
    ):
        raise ValueError("duplicate profile or source")
    if len({len(s.program.time_s) for s in drives}) != 1:
        raise ValueError("expected the same native sample count on all training drives")


def prepare(training: tuple[DriveMeasurement, ...]) -> Training:
    _validate_split(tuple(s.drive for s in training))
    physical = tuple(simulate(s.drive) for s in training)
    residual = np.stack(
        [
            voltage_residuals_mv(s.observed.voltage_v, p.voltage_v)
            for s, p in zip(training, physical, strict=True)
        ]
    )
    return Training(physical, residual)


@dataclass(frozen=True)
class Fitted:
    architecture: Architecture
    seed: int
    model: nn.Module
    center: np.ndarray
    spread: np.ndarray
    scale_mv: float
    profiles: tuple[str, ...]
    sources: tuple[str, ...]
    peak_a: float
    history: tuple[tuple[int, float], ...]
    batch_sha256: str

    def predict(self, physics: Physics, *, diagnostic: bool = False) -> np.ndarray:
        drive = physics.drive
        if (
            drive.cell == "NMC063"
            or drive.program.protocol_id in self.profiles
            or drive.source_sha256 in self.sources
        ):
            raise ValueError("training cell, profile or source reused")
        if -min(drive.program.current_a) > self.peak_a and not diagnostic:
            return physics.voltage_v.copy()
        x = (design(physics, self.architecture) - self.center) / self.spread
        with torch.no_grad():
            mv = self.model(torch.tensor(x, dtype=torch.float32)).flatten().numpy() * self.scale_mv
        return physics.voltage_v + mv / 1000

    def record(self) -> dict:
        digest = sha256()
        for x in (self.center, self.spread, *[p.detach().numpy() for p in self.model.parameters()]):
            digest.update(x.tobytes())
        return dict(
            model=self.architecture.name,
            seed=self.seed,
            parameters=sum(p.numel() for p in self.model.parameters()),
            weights_and_scaling_sha256=digest.hexdigest(),
            batch_sha256=self.batch_sha256,
            train_rmse_mv=self.history,
        )


def fit(training: Training, architecture: Architecture, seed: int, recipe: Recipe) -> Fitted:
    """Fixed final step, matched random batches by seed, statistics from training only."""
    if seed not in recipe.seeds or architecture not in recipe.architectures:
        raise ValueError("unregistered trial")
    raw = np.stack([design(p, architecture) for p in training.physical])
    center = raw.mean(axis=(0, 1))
    spread = np.maximum(raw.std(axis=(0, 1)), 1e-8)
    x = torch.tensor((raw - center) / spread, dtype=torch.float32)
    y = torch.tensor(training.residual_mv / recipe.output_scale_mv, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    batches = torch.randint(
        x.shape[1], (recipe.updates, len(x), recipe.samples_per_drive), generator=generator
    )
    width = architecture.width
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(x.shape[2], width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay
    )
    history = []
    rows = torch.arange(len(x))[:, None]
    for step in range(recipe.updates + 1):
        if step in (0, recipe.updates) or step % 50 == 0:
            with torch.no_grad():
                rmse = (
                    model(x).squeeze(-1) - y
                ).square().mean().sqrt().item() * recipe.output_scale_mv
                if not np.isfinite(rmse):
                    raise ValueError("non-finite training fit")
                history.append((step, rmse))
        if step == recipe.updates:
            break
        idx = batches[step]
        pred = model(x[rows, idx].flatten(0, 1)).flatten()
        loss = (pred - y[rows, idx].flatten()).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return Fitted(
        architecture,
        seed,
        model.eval().requires_grad_(False),
        center,
        spread,
        recipe.output_scale_mv,
        tuple(p.drive.program.protocol_id for p in training.physical),
        tuple(p.drive.source_sha256 for p in training.physical),
        max(-min(p.drive.program.current_a) for p in training.physical),
        tuple(history),
        sha256(batches.numpy().tobytes()).hexdigest(),
    )


def score(predicted_v: np.ndarray, reference_v: tuple[float, ...]) -> dict:
    return VoltageScore.from_residuals(voltage_residuals_mv(predicted_v, reference_v)).model_dump()


def controls(physics: Physics, ridge: DriveCalibration) -> dict[str, np.ndarray]:
    """Apply the fixed train-cell ridge models on the same SPMe trajectory."""
    x = physics.current_features
    if (
        ridge.spec != DEFAULT_SPEC
        or ridge.cell != "NMC063"
        or physics.drive.cell == ridge.cell
        or physics.drive.program.protocol_id in ridge.profiles
        or physics.drive.source_sha256 in ridge.sources
    ):
        raise ValueError("expected the frozen NMC063 ridge controls and an unseen cell")
    return dict(
        spme=physics.voltage_v,
        static=physics.voltage_v + (ridge.static_offset_mv + x[:, :2] @ ridge.static_mohm) / 1000,
        dynamic=physics.voltage_v + (ridge.dynamic_offset_mv + x @ ridge.dynamic_mohm) / 1000,
    )


def summarize(rows: list[dict], recipe: Recipe) -> dict:
    """Average profile RMSE equally within a seed, then summarize paired seeds."""
    if (
        len(rows) != 8
        or sorted(r["cell"] for r in rows) != ["NMC068"] * 4 + ["NMC069"] * 4
        or len({r["profile"] for r in rows}) != 8
        or len({r["source_sha256"] for r in rows}) != 8
    ):
        raise ValueError("expected eight distinct holdouts")
    baseline = {
        k: float(np.mean([r["controls"][k]["rmse_mv"] for r in rows]))
        for k in ("spme", "static", "dynamic")
    }
    stats = {}
    for arch in recipe.architectures:
        trials = []
        for seed in recipe.seeds:
            scores = [r["scores"][arch.name][str(seed)]["rmse_mv"] for r in rows]
            safe = [
                r["controls"]["spme"]["rmse_mv"] if r["above_training_peak"] else v
                for v, r in zip(scores, rows, strict=True)
            ]
            passes = [
                not r["above_training_peak"]
                and v
                <= (1 - recipe.target_reduction)
                * min(r["controls"][k]["rmse_mv"] for k in ("spme", "static"))
                for v, r in zip(scores, rows, strict=True)
            ]
            trials.append(
                dict(
                    seed=seed,
                    mean_rmse_mv=float(np.mean(scores)),
                    guarded_mean_rmse_mv=float(np.mean(safe)),
                    passes=sum(passes),
                )
            )
        values = [x["mean_rmse_mv"] for x in trials]
        stats[arch.name] = dict(
            trials=trials,
            median_mv=float(np.median(values)),
            min_mv=min(values),
            max_mv=max(values),
            guarded_median_mv=float(np.median([x["guarded_mean_rmse_mv"] for x in trials])),
            all_pass=all(x["passes"] == 8 for x in trials),
        )
    paired = []
    for arch in recipe.architectures:
        for reference in recipe.architectures:
            same_state = arch.concentrations == reference.concentrations
            compare_width = same_state and arch.width > reference.width
            compare_state = (
                arch.concentrations
                and not reference.concentrations
                and arch.width == reference.width
            )
            if arch.kind != reference.kind or not (compare_width or compare_state):
                continue
            trial = stats[arch.name]["trials"]
            control = stats[reference.name]["trials"]
            differences = [
                t["mean_rmse_mv"] - c["mean_rmse_mv"] for t, c in zip(trial, control, strict=True)
            ]
            paired.append(
                dict(
                    candidate=arch.name,
                    reference=reference.name,
                    difference_mv=differences,
                    median_difference_mv=float(np.median(differences)),
                    lower_rmse_count=sum(v < 0 for v in differences),
                )
            )
    return dict(controls=baseline, models=stats, paired=paired)
