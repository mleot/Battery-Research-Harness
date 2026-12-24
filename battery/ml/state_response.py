"""Differentiate through the SPMe states and the neural voltage correction."""

import numpy as np
import torch

from battery.ml.state_design import FIELDS, StateStudy, features
from battery.ml.state_network import StateResidual
from battery.simulation.models import SimulationSpec
from battery.simulation.parameters import COORDINATES
from battery.simulation.sensitivities import Response
from battery.simulation.solver import Simulator


def bind_state(low: Simulator, models: tuple[StateResidual, ...]) -> Response:
    """Bind a Chen2020 ensemble to one fixed test current at the training SOC."""
    expected = SimulationSpec(
        experiment=low.spec.experiment, requested_fields=("Voltage [V]", *FIELDS)
    )
    bound = StateStudy().log_bound
    if (
        low.coordinates != COORDINATES
        or low.spec != expected
        or len({m.states for m in models}) != 1
    ):
        raise ValueError("expected SPMe in pilot order with all fields and one ensemble")
    for model in models:
        model.cpu().double().eval()

    def response(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if np.any(np.abs(q) > bound):
            raise ValueError("outside trained log-parameter bounds")
        solution = low.solve(q, field_derivatives=True)
        gradients = solution.field_jacobians
        assert gradients is not None and solution.jacobian_v is not None
        x = torch.from_numpy(features(low.spec.experiment, solution, q)).requires_grad_()
        residual_v = torch.stack([model(x) for model in models]).mean(dim=0) * 0.001
        # No mixing across knots in the network. The current history is independent of q.
        partial = torch.autograd.grad(residual_v.sum(), x)[0].numpy()
        trace_grad = np.stack([gradients[key] for key in ("Voltage [V]", *FIELDS)], axis=1)
        total = partial[:, 7:11] + np.einsum("ti,tij->tj", partial[:, 11:], trace_grad)
        return solution.voltage_v + residual_v.detach().numpy(), solution.jacobian_v + total

    return response
