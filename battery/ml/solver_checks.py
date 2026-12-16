"""Physics checks shared by inference and training hosts."""

import numpy as np

from battery.domain.base import DomainModel
from battery.ml.field_constraints import FieldOptions
from battery.ml.joint_design import SPATIAL
from battery.simulation.solver import Trajectory

TOTAL = "Total lithium [mol]"
SALT = "Total lithium in electrolyte [mol]"
FLUX = "Electrolyte flux [mol.m-2.s-1]"
TEMP = "Volume-averaged cell temperature [K]"
OUTPUTS = ("Voltage [V]", *SPATIAL, TOTAL, SALT, FLUX, TEMP)


class SolverChecks(DomainModel):
    total_drift_relative: float
    electrolyte_drift_relative: float
    collector_flux_mol_m2_s: float
    temperature_error_k: float


def check_solver(solution: Trajectory, temperature_k: float, options: FieldOptions) -> SolverChecks:
    def drift(name: str) -> float:
        series = solution.fields[name]
        return float(np.max(abs(series / series[0] - 1)))

    checks = SolverChecks(
        total_drift_relative=drift(TOTAL),
        electrolyte_drift_relative=drift(SALT),
        collector_flux_mol_m2_s=np.max(abs(solution.fields[FLUX][[0, -1]])),
        temperature_error_k=np.max(abs(solution.fields[TEMP] - temperature_k)),
    )
    if max(checks.model_dump().values()) > options.tolerance:
        raise ValueError(f"solver checks failed {checks}")
    return checks
