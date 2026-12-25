"""Evaluate research models with the full SPMe voltage expression and independent references."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from battery.ml.adaptive import PredictionSpec
from battery.ml.spme_dynamics import DT, TIMES, history
from battery.simulation.spme_operator import Cell, cell, linear_states


@dataclass(frozen=True)
class Drive:
    cell: Cell
    current_a: np.ndarray
    solid: np.ndarray
    z: np.ndarray
    features: np.ndarray

    @classmethod
    def prepare(cls, model: Cell, current_a: np.ndarray) -> "Drive":
        if current_a.shape != TIMES.shape:
            raise ValueError("expected one 600 s drive at 5 s resolution")
        solid, z = linear_states(model, current_a[None], DT)
        if np.any((solid <= 0) | (solid >= 1)):
            raise ValueError("invalid solid stoichiometry")
        return cls(model, current_a, solid[0], z[0], history(z[0]))

    @torch.no_grad()
    def predict(self, operator: nn.Module) -> tuple[np.ndarray, np.ndarray]:
        """Return raw predicted terminal voltage in V and 60 salt concentrations in mol/L."""
        correction = operator(
            torch.tensor(self.features[None], dtype=torch.float32),
            torch.tensor(self.cell.mass, dtype=torch.float32),
        )[0].numpy()
        salt = 1 + self.z + correction
        if (
            not np.isfinite(salt).all()
            or np.min(salt) <= 0.01
            or np.max(abs(salt @ self.cell.mass - 1)) > 1e-7
        ):
            raise ValueError("invalid salt or inventory in rollout")
        voltage = self.cell.voltage(self.solid, salt, self.current_a)
        if not np.isfinite(voltage).all():
            raise ValueError("nonfinite terminal voltage")
        if np.any((voltage < 2.5) | (voltage > 4.2)):
            raise ValueError("voltage beyond Chen2020 cutoffs")
        return voltage, salt

    def compare(self, operator: nn.Module, voltage_v: np.ndarray, salt_mol_l: np.ndarray) -> dict:
        if voltage_v.shape != TIMES.shape or salt_mol_l.shape != self.z.shape:
            raise ValueError("unaligned reference")
        if not np.isfinite(voltage_v).all() or not np.isfinite(salt_mol_l).all():
            raise ValueError("nonfinite reference")
        v, c = self.predict(operator)
        return dict(
            voltage_v=v.tolist(),
            salt_mol_m3=(c[:, 0] * 1000).tolist(),
            voltage_rmse_mv=float(1000 * np.sqrt(np.mean((v - voltage_v) ** 2))),
            salt_rmse_mol_m3=float(1000 * np.sqrt(np.mean((c - salt_mol_l) ** 2))),
            peak_mv=float(1000 * np.max(abs(v - voltage_v))),
            max_inventory_error_mol_m3=float(1000 * np.max(abs(c @ self.cell.mass - 1))),
            initial_error_mol_m3=float(1000 * np.max(abs(c[0] - 1))),
        )


def aggregate(rows: list[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("empty validation group")
    values = {
        k: float(np.sqrt(np.mean(np.square([row[k] for row in rows]))))
        for k in ("voltage_rmse_mv", "salt_rmse_mol_m3")
    }
    for k in ("peak_mv", "max_inventory_error_mol_m3", "initial_error_mol_m3"):
        values[k] = max(row[k] for row in rows)
    return values


def frontier(costs: np.ndarray) -> list[bool]:
    """Minimize every column. Tied points share membership, with no implicit scalar score."""
    if costs.ndim != 2 or min(costs.shape) < 1 or not np.isfinite(costs).all():
        raise ValueError("finite candidates and at least one objective required")
    return [not np.any(np.all(costs <= row, axis=1) & np.any(costs < row, axis=1)) for row in costs]


def seed_summary(runs: list[dict]) -> dict:
    """Summarize matched initializations without pooling validation and test drives."""
    result = {}
    for key in ("metrics", "test_metrics"):
        metrics = {}
        for quantity in ("voltage_rmse_mv", "salt_rmse_mol_m3", "peak_mv"):
            x = np.array([r[key][quantity] for r in runs])
            if not x.size or not np.isfinite(x).all():
                raise ValueError("expected finite scores across seeds")
            metrics[quantity] = dict(
                median=float(np.median(x)), low=float(x.min()), high=float(x.max())
            )
        result[key] = metrics
    return result


def simulate_drive(
    operator: nn.Module,
    *,
    time_s: tuple[float, ...],
    current_a: tuple[float, ...],
    initial_soc: float,
    temperature_c: float = 25.0,
) -> dict:
    """Evaluate a research model on a new full-horizon drive, without supervised labels."""
    # Reuse the nominal transport envelope. The network is supplied by the caller.
    spec = PredictionSpec(
        mode="spme_hybrid",
        time_s=time_s,
        current_a=current_a,
        initial_soc=initial_soc,
        temperature_c=temperature_c,
    )
    if spec.outside() or spec.time_s[-1] != TIMES[-1]:
        raise ValueError("expected a supported 600 s transport profile")
    current = np.interp(TIMES, spec.time_s, spec.current_a)
    drive = Drive.prepare(cell(initial_soc, temperature_c), current)
    v, salt = drive.predict(operator)
    baseline = 1 + drive.z
    baseline_v = drive.cell.voltage(drive.solid, baseline, current)
    return dict(
        time_s=TIMES.tolist(),
        current_a=current.tolist(),
        voltage_v=v.tolist(),
        salt_mol_m3=(salt * 1000).tolist(),
        baseline_salt_mol_m3=(baseline * 1000).tolist(),
        correction_mol_m3=((salt - baseline) * 1000).tolist(),
        baseline_voltage_v=baseline_v.tolist(),
        voltage_change_mv=((v - baseline_v) * 1000).tolist(),
        initial_soc=initial_soc,
        temperature_c=temperature_c,
    )
