"""Through-thickness particle diffusion driven by the learned reaction redistribution."""

import pybamm


def attach_particles(
    model: pybamm.BaseBatteryModel,
    values: pybamm.ParameterValues,
    negative: pybamm.Symbol,
    positive: pybamm.Symbol,
) -> None:
    """Add signed radial deviations about the SPMe particles on the DFN mesh."""
    variables = model.variables
    shift = pybamm.Scalar(0)
    for side, source, sign in (("negative", negative, -1), ("positive", positive, 1)):
        title = side.capitalize()
        radius = pybamm.Parameter(f"{title} particle radius [m]")
        diffusivity = pybamm.Parameter(f"{title} particle diffusivity [m2.s-1]")
        fraction = values[f"{title} electrode active material volume fraction"]
        area = 3 * fraction / radius
        deviation = pybamm.Variable(
            f"{title} particle deviation [mol.m-3]",
            domain=f"{side} particle",
            auxiliary_domains={"secondary": f"{side} electrode", "tertiary": "current collector"},
        )
        model.rhs[deviation] = diffusivity * pybamm.div(pybamm.grad(deviation))
        model.initial_conditions[deviation] = pybamm.Scalar(0)
        model.boundary_conditions[deviation] = {
            "left": (pybamm.Scalar(0), "Neumann"),
            "right": (-source / (pybamm.constants.F * area * diffusivity), "Neumann"),
        }
        surface = f"{title} particle surface concentration [mol.m-3]"
        base = variables[surface]
        local = base + pybamm.surf(deviation)
        variables[surface] = local
        variables[deviation.name] = deviation
        maximum = values[f"Maximum concentration in {side} electrode [mol.m-3]"]
        ocp = values[f"{title} electrode OCP [V]"]
        shift += sign * pybamm.x_average(ocp(local / maximum) - ocp(base / maximum))
    variables["Solid OCP shift [V]"] = pybamm.Index(shift, 0)
    variables["Voltage [V]"] = variables["Voltage [V]"] + variables["Solid OCP shift [V]"]


DEVIATIONS = tuple(f"{side} particle deviation [mol.m-3]" for side in ("Negative", "Positive"))
