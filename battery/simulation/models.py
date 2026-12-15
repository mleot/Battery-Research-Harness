"""Pinned model configuration and symbolic discovery. Import PyBaMM only on demand."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Self

if TYPE_CHECKING:
    import pybamm

from pydantic import Field, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.diagnostics import AnalysisWarning
from battery.domain.protocol import ProtocolProgram
from battery.simulation.parameters import ParameterSet

Family = Literal["SPM", "SPMe", "DFN"]
ElectrodeOption = NonBlankText | tuple[NonBlankText, NonBlankText]


class LithiumIonModelOptions(DomainModel):
    thermal: NonBlankText = "isothermal"
    sei: ElectrodeOption = "none"
    lithium_plating: ElectrodeOption = "none"
    particle: ElectrodeOption = "Fickian diffusion"
    particle_mechanics: ElectrodeOption = "none"

    def backend_options(self) -> dict[str, ElectrodeOption]:
        return {
            "thermal": self.thermal,
            "SEI": self.sei,
            "lithium plating": self.lithium_plating,
            "particle": self.particle,
            "particle mechanics": self.particle_mechanics,
        }


class ModelSpec(DomainModel):
    family: Family = "SPMe"
    backend: Literal["pybamm"] = "pybamm"
    backend_version: Literal["26.12.0.0"] = "26.12.0.0"
    options: LithiumIonModelOptions = LithiumIonModelOptions()


class MeshSpec(DomainModel):
    electrode_points: int = Field(default=20, ge=5, le=100, strict=True)
    separator_points: int = Field(default=20, ge=5, le=100, strict=True)
    particle_points: int = Field(default=6, ge=5, le=100, strict=True)


class SolverSpec(DomainModel):
    solver: Literal["IDAKLU"] = "IDAKLU"
    rtol: float = Field(default=1e-8, gt=0, lt=1)
    atol: float = Field(default=1e-9, gt=0, lt=1)


class SimulationSpec(DomainModel):
    method_version: Literal["1.0"] = "1.0"
    model: ModelSpec = ModelSpec()
    parameters: ParameterSet = ParameterSet()
    experiment: ProtocolProgram
    initial_soc: float = Field(default=0.75, gt=0, lt=1)
    mesh: MeshSpec = MeshSpec()
    solver: SolverSpec = SolverSpec()
    requested_fields: tuple[NonBlankText, ...] = ("Voltage [V]",)

    @model_validator(mode="after")
    def _fields(self) -> Self:
        if "Voltage [V]" not in self.requested_fields or len(set(self.requested_fields)) != len(
            self.requested_fields
        ):
            raise ValueError("request Voltage [V] and unique optional fields")
        return self


class ModelInspection(DomainModel):
    spec: ModelSpec
    required_parameters: tuple[str, ...] = ()
    exposed_fields: tuple[str, ...] = ()
    missing_parameters: tuple[str, ...] = ()
    diagnostics: tuple[AnalysisWarning, ...] = ()


class ModelOptionCatalog(DomainModel):
    backend_version: str
    options: dict[str, tuple[str, ...]]
    models: tuple[ModelInspection, ...]

    def search(self, query: str) -> tuple[str, ...]:
        terms = set(self.options)
        for key, values in self.options.items():
            terms.update(f"{key} = {v}" for v in values)
        for model in self.models:
            terms.update(model.required_parameters)
            terms.update(model.exposed_fields)
        return tuple(sorted(term for term in terms if query.casefold() in term.casefold()))


def build_model(spec: ModelSpec) -> tuple[pybamm.BaseBatteryModel, pybamm.ParameterValues]:
    import pybamm

    if pybamm.__version__ != spec.backend_version:
        raise ValueError(f"expected PyBaMM {spec.backend_version}, found {pybamm.__version__}")
    family = getattr(pybamm.lithium_ion, spec.family)
    model = family(options=spec.options.backend_options())
    return model, pybamm.ParameterValues("Chen2020")


def inspect_pybamm_model(spec: ModelSpec) -> ModelInspection:
    """Inspect the actual symbolic graph and try processing it with Chen2020."""
    import pybamm

    details = {}
    try:
        model, values = build_model(spec)
        required = {p.name for p in model.parameters}
        missing = required.difference(values.keys())
        details = dict(
            required_parameters=tuple(sorted(required)),
            exposed_fields=tuple(sorted(model.variables)),
            missing_parameters=tuple(sorted(missing)),
        )
        if missing:
            raise ValueError(f"Chen2020 lacks {sorted(missing)}")
        values.process_model(model)
    except (
        ValueError,
        KeyError,
        NotImplementedError,
        pybamm.OptionError,
        pybamm.ModelError,
    ) as exc:
        return ModelInspection(
            spec=spec,
            **details,
            diagnostics=(
                AnalysisWarning(code="incompatible_model", severity="error", message=str(exc)),
            ),
        )
    return ModelInspection(spec=spec, **details)


def model_catalog() -> ModelOptionCatalog:
    import pybamm

    options = pybamm.BatteryModelOptions({}).possible_options
    return ModelOptionCatalog(
        backend_version=pybamm.__version__,
        options={
            k: tuple(map(str, options[k])) for k in LithiumIonModelOptions().backend_options()
        },
        models=tuple(inspect_pybamm_model(ModelSpec(family=f)) for f in ("SPM", "SPMe", "DFN")),
    )
