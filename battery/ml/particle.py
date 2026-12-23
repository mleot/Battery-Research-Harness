"""Chen2020 negative particle operator. Current is charging-positive throughout."""

from functools import cache

import numpy as np
import pybamm
from scipy.interpolate import BarycentricInterpolator

from battery.domain.protocol import ProtocolProgram
from battery.simulation.models import MeshSpec, ModelSpec, SimulationSpec, build_model
from battery.simulation.solver import Simulator

SECONDS = np.arange(601)
RADII = np.linspace(0, 1, 21)
SCALE = 1000.0  # mol/m³ per dimensionless concentration increment
FIELD = "X-averaged negative particle concentration [mol.m-3]"
SURFACE = "X-averaged negative particle surface concentration [mol.m-3]"


@cache
def diffusion_constants() -> tuple[float, float]:
    """Dimensionless diffusivity and surface gradient per ampere for this SPM."""
    _, values = build_model(ModelSpec(family="SPM"))
    radius = values["Negative particle radius [m]"]
    diffusivity = values["Negative particle diffusivity [m2.s-1]"]
    area = values["Electrode height [m]"] * values["Electrode width [m]"]
    length = values["Negative electrode thickness [m]"]
    specific_area = 3 * values["Negative electrode active material volume fraction"] / radius
    return (
        600 * diffusivity / radius**2,
        radius / (SCALE * area * length * 96485.33212 * diffusivity * specific_area),
    )


def reference_field(current_a: np.ndarray) -> np.ndarray:
    """Return 21 radial samples × 601 times in mol/m³ at 50% initial SOC."""
    if current_a.shape != (601,) or current_a[0] != 0:
        raise ValueError("expected a 1 Hz profile beginning at rest")
    spec = SimulationSpec(
        model=ModelSpec(family="SPM"),
        initial_soc=0.5,
        mesh=MeshSpec(particle_points=10),
        requested_fields=("Voltage [V]", FIELD, SURFACE),
        experiment=ProtocolProgram(
            protocol_id="particle", revision=1, time_s=SECONDS, current_a=current_a
        ),
    )
    fields = Simulator(spec).solve().fields
    cells = fields[FIELD]

    # The pinned Galerkin mesh represents an even polynomial, with a surface node.
    nodes = np.append(pybamm.SymmetricPolynomialGalerkin1DSubMesh.gauss_rule(9)[0], 1)
    if not np.allclose(cells[-1], fields[SURFACE], atol=1e-6, rtol=0):
        raise ValueError("expected the last radial node at the particle surface")
    return BarycentricInterpolator(nodes**2, cells)(RADII**2)


def random_currents(length: float, count: int, seed: int) -> np.ndarray:
    """Periodic Gaussian field (Eq. 6), shifted to zero current at t=0."""
    if not np.isfinite(length) or length <= 0 or count < 1:
        raise ValueError("positive length and count required")
    t = SECONDS[:-1]
    kernel = np.exp(-2 * (np.sin(np.pi * np.subtract.outer(t, t) / 600) / length) ** 2)
    factor = np.linalg.cholesky(kernel + 1e-10 * np.eye(len(t)))
    x = np.random.default_rng(seed).standard_normal((count, 600)) @ factor.T
    return np.column_stack([x - x[:, :1], np.zeros(count)]).astype("float32")


def application_currents() -> dict[str, np.ndarray]:
    """Figure 3 application profiles, sign converted, with one-second transitions."""
    result = {}
    for name, shape in {
        "cc": np.ones(601),
        "pulse": (SECONDS < 300).astype(float),
        "staircase": 1 - 0.2 * np.minimum(SECONDS // 120, 4),
        "reversal": np.where(SECONDS < 300, 0.5, -1.0),
    }.items():
        shape[0] = 0
        result[name] = np.outer([-2.5, -0.5, 0.5, 2.5], shape)
    return result


def operator_field(
    model: dict[str, np.ndarray], initial_mol_m3: float, currents_a: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    """Evaluate a numeric export as [member, profile, radius, time], without torch."""
    if (
        currents_a.ndim != 2
        or currents_a.shape[1] != 601
        or np.any(currents_a[:, 0] != 0)
        or not np.isfinite(currents_a).all()
    ):
        raise ValueError("expected finite 601-sample profiles starting at rest")
    if radii.ndim != 1 or not np.all((0 <= radii) & (radii <= 1)):
        raise ValueError("fractional radii must be in [0,1]")
    tau = SECONDS[:, None] / 600
    phase = tau * model["b"]
    features = np.concatenate((np.cos(phase), np.sin(phase)), axis=-1)
    time = tau * (np.tanh(features @ model["time_in"]) @ model["time_out"])
    radial = np.tanh(np.cos(radii[:, None] * model["a"]) @ model["radial_in"]) @ model["radial_out"]
    branch = currents_a @ model["branch"]
    space = branch[:, :, None, :] * radial[:, None, :, :]
    delta = space @ time.transpose(0, 2, 1)[:, None, :, :]
    return initial_mol_m3 + SCALE * delta


def surface_nmapes(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Surface NMAPE (%) by profile. A constant reference has no normalization range."""
    if predicted.shape[-2:] != reference.shape or reference.ndim != 2 or reference.shape[1] != 601:
        raise ValueError("expected aligned 601-sample surface series")
    span = np.ptp(reference, axis=-1)
    if not np.isfinite(predicted).all() or not np.isfinite(reference).all() or np.any(span <= 1e-8):
        raise ValueError("finite predictions and a varying reference are required")
    return 100 * np.mean(abs(predicted - reference), axis=-1) / span


def switching_currents(count: int, seed: int) -> np.ndarray:
    """Independent irregular 5–90 second pulses with rest, charge and discharge."""
    if count < 1:
        raise ValueError("expected a positive number of profiles")
    rng = np.random.default_rng(seed)
    profiles = np.zeros((count, 601))
    for profile in profiles:
        start = 1
        while start < 601:
            stop = start + rng.integers(5, 91)
            profile[start:stop] = rng.choice([-2.5, -1.0, 0.0, 1.0, 2.5])
            start = stop
    return profiles
