"""Use the DFN tangent with fixed, pretrained SPMe residual networks."""

import numpy as np

from battery.ml.anchored import Anchor, ResidualOperator
from battery.ml.discrepancy import Correction
from battery.ml.discrepancy_design import DiscrepancySpec
from battery.ml.recovery_metrics import MatchedScores
from battery.simulation.sensitivities import Response
from battery.simulation.solver import Simulator

BASELINES = ("SPMe", "Voltage", "Jacobian")


def bind_methods(
    spme: Simulator, correction: Correction, models: dict[str, ResidualOperator]
) -> dict[str, Response]:
    """Leave learned nonlinear terms untouched. Only the affine part changes."""
    responses = {"SPMe": spme.response, "SPMe+tangent": correction.bind(spme)}
    if set(models) != set(BASELINES[1:]) or np.any(correction.weights_v):
        raise ValueError("expected two frozen networks and an affine correction")
    nominal = Anchor.from_solver(spme)
    adjusted = Anchor(
        nominal.current_a,
        nominal.voltage_v + correction.offset_v,
        nominal.jacobian_v + correction.slope_v,
    )
    for name, model in models.items():
        responses[name] = model.bind(nominal)
        responses[name + "+tangent"] = model.bind(adjusted)
    return responses


def confirmed(profiles: dict[str, MatchedScores], spec: DiscrepancySpec) -> dict[str, bool]:
    if set(profiles) != {"pulse", "wave"}:
        raise ValueError("require both confirmation profiles")
    result = {}
    for name in BASELINES:
        passed = True
        for scores in profiles.values():
            if scores.paired < spec.minimum_pairs:
                passed = False
                continue
            raw = scores.methods[name]
            corrected = scores.methods[name + "+tangent"]
            passed = passed and bool(
                raw.median_absolute_log_error
                and corrected.median_absolute_log_error is not None
                and corrected.median_absolute_log_error
                <= (1 - spec.improvement) * raw.median_absolute_log_error
                and corrected.bound_hits < raw.bound_hits
                and corrected.failed_starts <= raw.failed_starts
                and corrected.failed_fits <= raw.failed_fits
            )
        result[name] = passed
    return result
