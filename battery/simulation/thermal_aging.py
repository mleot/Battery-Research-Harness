"""Coupled SPMe heat and lithium accounting for a bounded synthetic pulse experiment."""

from typing import Literal, Self

import numpy as np
import pybamm
from pydantic import Field, model_validator
from scipy.integrate import trapezoid

from battery.domain.base import DomainModel
from battery.domain.protocol import ProtocolProgram
from battery.simulation.models import ModelSpec
from battery.simulation.solver import SimulationError, pybamm_current_a

Mechanisms = Literal["none", "sei", "sei_plating", "coupled"]
PERIOD_S = 1800


class ThermalStudy(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    thermal: Literal["isothermal", "lumped"]
    mechanisms: Mechanisms
    pairs: int = Field(default=3, ge=1, le=3, strict=True)
    heat_transfer_w_m2_k: Literal[10, 20] = 10
    sample_s: Literal[1, 0.5, 0.25] = 0.5
    particle_points: Literal[12, 24] = 12
    ambient_c: Literal[25] = 25
    initial_soc: Literal[0.65] = 0.65

    @model_validator(mode="after")
    def _cooling(self) -> Self:
        if self.thermal == "isothermal" and self.heat_transfer_w_m2_k != 10:
            raise ValueError("a cooling comparison needs lumped thermal dynamics")
        return self

    def options(self) -> dict[str, str]:
        return {
            "thermal": self.thermal,
            "surface temperature": "ambient",
            "heat of mixing": "true" if self.thermal == "lumped" else "false",
            "particle mechanics": "swelling only",
            "stress-induced diffusion": "true",
            "SEI": "none" if self.mechanisms == "none" else "solvent-diffusion limited",
            "SEI film resistance": "none" if self.mechanisms == "none" else "distributed",
            "SEI porosity change": "false",
            "lithium plating porosity change": "false",
            "lithium plating": "partially reversible"
            if self.mechanisms in ("sei_plating", "coupled")
            else "none",
            "loss of active material": "stress-driven" if self.mechanisms == "coupled" else "none",
        }

    def protocol(self) -> ProtocolProgram:
        # Five-second ramps, matched ±1 C plateaus, and intervening rests.
        local = (5, 605, 610, 905, 910, 1510, 1515, 1800)
        return ProtocolProgram(
            protocol_id="okane-pulse-pairs",
            revision=1,
            time_s=(0,) + tuple(k * PERIOD_S + t for k in range(self.pairs) for t in local),
            current_a=(0,) + (-5, -5, 0, 0, 5, 5, 0, 0) * self.pairs,
        )


class HeatBalance(DomainModel):
    generated_j: float
    to_ambient_j: float
    stored_j: float
    residual_j: float
    capacity_j_k: float = Field(gt=0)
    cooling_area_m2: float = Field(gt=0)


class Inventory(DomainModel):
    time_s: int
    voltage_v: float
    temperature_c: float
    active_lithium_mol: float
    sei_umol: float
    plated_umol: float
    dead_umol: float
    inactive_material_umol: float
    negative_lam_pct: float
    positive_lam_pct: float
    generated_w: float | None
    to_ambient_w: float | None


class ThermalResult(DomainModel):
    spec: ThermalStudy
    voltage_min_v: float
    voltage_max_v: float
    temperature_peak_c: float
    heat: HeatBalance | None
    peak_plated_umol: float
    max_inventory_error_mol: float
    max_pool_error_mol: float
    throughput_ah: float
    history: tuple[Inventory, ...]
    samples: tuple[Inventory, ...]


def _thermal_balance(
    sol: pybamm.Solution, temperature_k: np.ndarray, spec: ThermalStudy, area: float
) -> HeatBalance:
    generated = sol["Total heating [W]"].entries
    cooling = sol["Surface to environment heat flux [W]"].entries
    capacity = (
        sol["Cell thermal volume [m3]"].entries
        * sol["Volume-averaged effective heat capacity [J.K-1.m-3]"].entries
    )
    expected = area * spec.heat_transfer_w_m2_k * (temperature_k - (273.15 + spec.ambient_c))
    if not np.allclose(cooling, expected, rtol=1e-7, atol=1e-9) or np.ptp(capacity) > 1e-8:
        raise SimulationError("unexpected cooling flux or variable heat capacity")
    heat = trapezoid(generated, sol.t)
    expelled = trapezoid(cooling, sol.t)
    stored = trapezoid(capacity, temperature_k)
    residual = heat - expelled - stored
    if heat <= 0 or abs(residual) > 0.0005 * heat:
        raise SimulationError("heat balance exceeds quadrature tolerance")
    return HeatBalance(
        generated_j=heat,
        to_ambient_j=expelled,
        stored_j=stored,
        residual_j=residual,
        capacity_j_k=capacity[0],
        cooling_area_m2=area,
    )


def _inventory(
    sol: pybamm.Solution, negative_volume: float, indices: np.ndarray, lumped: bool
) -> tuple[tuple[Inventory, ...], float, float, float]:
    def change(field: str) -> np.ndarray:
        values = sol[field].entries
        return values - values[0]

    active = sol["Total lithium [mol]"].entries
    sei = change("Loss of lithium to negative SEI [mol]")
    plating = change("Loss of lithium to negative lithium plating [mol]")
    dead = negative_volume * change("Volume-averaged negative dead lithium concentration [mol.m-3]")
    plated = plating - dead
    inactive = sum(
        change(f"Loss of lithium due to loss of active material in {side} electrode [mol]")
        for side in ("negative", "positive")
    )
    # PyBaMM's plating loss combines still-plated metal and dead lithium. Independently
    # check the split against the direct concentration and the side-reaction budget.
    direct = negative_volume * change(
        "Volume-averaged negative lithium plating concentration [mol.m-3]"
    )
    side = change("Total lithium lost to side reactions [mol]")
    lost = change("Total lithium lost [mol]")
    pool_error = np.max(np.abs([plated - direct, side - sei - plating, lost - side - inactive]))
    error = np.max(abs(active[0] - active - sei - plating - inactive))
    if (
        not np.isfinite([error, pool_error]).all()
        or error > 1e-8
        or pool_error > 1e-9
        or min(dead.min(), plated.min(), sei.min(), inactive.min()) < -1e-9
    ):
        raise SimulationError("lithium inventory violated")
    lam_n = change("Loss of active material in negative electrode [%]")
    lam_p = change("Loss of active material in positive electrode [%]")
    voltage = sol["Voltage [V]"].entries
    temperature = sol["Volume-averaged cell temperature [C]"].entries
    generation = sol["Total heating [W]"].entries if lumped else None
    cooling = sol["Surface to environment heat flux [W]"].entries if lumped else None
    history = tuple(
        Inventory(
            time_s=sol.t[j],
            voltage_v=voltage[j],
            temperature_c=temperature[j],
            generated_w=None if generation is None else generation[j],
            to_ambient_w=None if cooling is None else cooling[j],
            active_lithium_mol=active[j],
            sei_umol=1e6 * sei[j],
            plated_umol=1e6 * plated[j],
            dead_umol=1e6 * dead[j],
            inactive_material_umol=1e6 * inactive[j],
            negative_lam_pct=lam_n[j],
            positive_lam_pct=lam_p[j],
        )
        for j in indices
    )
    return history, float(error), float(pool_error), float(plated.max() * 1e6)


def run_thermal(spec: ThermalStudy) -> ThermalResult:
    """Solve exactly one recipe. Unavailable physics, cutoffs or failed balances stop the run."""
    if pybamm.__version__ != ModelSpec().backend_version:
        raise SimulationError("unverified PyBaMM version for the thermal study")
    program = spec.protocol()
    times = np.asarray(program.time_s)
    current = pybamm_current_a(program)
    model = pybamm.lithium_ion.SPMe(options=spec.options())
    params = pybamm.ParameterValues("OKane2022")
    params.update(
        {
            "Initial temperature [K]": 273.15 + spec.ambient_c,
            "Ambient temperature [K]": 273.15 + spec.ambient_c,
            "Total heat transfer coefficient [W.m-2.K-1]": spec.heat_transfer_w_m2_k,
        }
    )
    params.set_initial_state(spec.initial_soc, options=model.options)
    params["Current function [A]"] = pybamm.Interpolant(times, current, pybamm.t)
    solver = pybamm.IDAKLUSolver(rtol=1e-8, atol=1e-10)
    mesh = dict(
        model.default_var_pts,
        x_n=20,
        x_s=20,
        x_p=20,
        r_n=spec.particle_points,
        r_p=spec.particle_points,
    )
    sim = pybamm.Simulation(
        model,
        parameter_values=params,
        solver=solver,
        var_pts=mesh,
        submesh_types=model.default_submesh_types,
    )
    grid = np.arange(0, times[-1] + spec.sample_s, spec.sample_s)
    sol = sim.solve(t_eval=times, t_interp=grid)
    if sol.termination != "final time" or not np.array_equal(sol.t, grid):
        raise SimulationError(f"incomplete thermal study: {sol.termination}")
    voltage = sol["Voltage [V]"].entries
    temperature = sol["Volume-averaged cell temperature [K]"].entries
    if not np.isfinite([voltage, temperature]).all() or not np.allclose(
        sol["Current [A]"].entries, np.interp(grid, times, current)
    ):
        raise SimulationError("invalid state or drive mismatch")
    heat = None
    if spec.thermal == "lumped":
        heat = _thermal_balance(sol, temperature, spec, params["Cell cooling surface area [m2]"])
    negative_volume = (
        params["Negative electrode thickness [m]"]
        * params["Electrode width [m]"]
        * params["Electrode height [m]"]
    )
    selected = np.union1d(np.arange(0, times[-1], 60), times)
    samples, error, pool_error, plated = _inventory(
        sol, negative_volume, np.searchsorted(grid, selected), heat is not None
    )
    return ThermalResult(
        spec=spec,
        voltage_min_v=voltage.min(),
        voltage_max_v=voltage.max(),
        temperature_peak_c=temperature.max() - 273.15,
        heat=heat,
        peak_plated_umol=plated,
        max_inventory_error_mol=error,
        max_pool_error_mol=pool_error,
        throughput_ah=trapezoid(abs(current), times) / 3600,
        history=tuple(row for row in samples if row.time_s % PERIOD_S == 0),
        samples=samples,
    )
