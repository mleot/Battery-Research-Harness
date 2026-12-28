"""Real backend and optional tool integration tests, plus dependency-free contracts."""

import asyncio
import importlib.util
import json
import os
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from pydantic import ValidationError

from battery.data.adapters.parquet import LocalArtifactStore, LocalParquetRepository
from battery.data.adapters.pybamm import replay_program
from battery.domain.parameter import ScalarParameter
from battery.domain.protocol import ProtocolProgram
from battery.simulation.models import (
    LithiumIonModelOptions,
    ModelSpec,
    SimulationSpec,
    inspect_pybamm_model,
    model_catalog,
)
from battery.simulation.parameters import ParameterSet
from battery.tools.mcp_server import call_mcp_tool
from battery.tools.runtime import build_default_registry
from battery.workflows.executor import execute_workflow
from battery.workflows.graph import WorkflowSpec, compile_workflow
from examples.synthetic_database import write_synthetic_database

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.science.impedance import ImpedanceFitSpec, fit_impedance
    from battery.simulation.inference import ParameterFitSpec, fit_parameters
    from battery.simulation.sensitivities import SensitivitySpec, check_derivatives, screen
    from battery.simulation.solver import SimulationError, Simulator


def program() -> ProtocolProgram:
    return replay_program(
        pl.DataFrame(
            {
                "test_time_second": [10.0, 15.0, 20.0, 40.0, 90.0],
                "current_ampere": [1.0, 0.0, -2.0, -2.0, -2.0],
                "voltage_volt": [4.0] * 5,
            }
        ),
        protocol_id="example",
        revision=1,
    )


class ContractTests(unittest.TestCase):
    def test_canonical_replay_and_invalid_grids(self) -> None:
        self.assertEqual(program().time_s, (0, 5, 10, 30, 80))
        for extra in (
            dict(time_s=(0.0, 0.0)),
            dict(current_a=(1.0,)),
            dict(convention="discharge_positive"),
            dict(time_s=(0.0, float("nan"))),
            dict(interpolation="hold"),
        ):
            with self.assertRaises(ValidationError):
                ProtocolProgram.model_validate(program().model_dump() | extra)

    def test_units_and_overrides(self) -> None:
        r = ScalarParameter(parameter_id="R_n", value=4e-6, unit="m")
        for values in (
            (r, r),
            (r.model_copy(update={"unit": "um"}),),
            (r.model_copy(update={"parameter_id": "wrong"}),),
        ):
            with self.assertRaises(ValidationError):
                ParameterSet(values=values)
        with self.assertRaises(ValidationError):
            ModelSpec(backend_version="any")


@unittest.skipUnless(SIM, "install the simulation extra")
class SimulationTests(unittest.TestCase):
    def test_real_models_sign_and_discovery(self) -> None:
        catalog = model_catalog()
        self.assertIn("thermal = lumped", catalog.search("thermal"))
        self.assertEqual([m.spec.family for m in catalog.models], ["SPM", "SPMe", "DFN"])
        for model in catalog.models:
            self.assertFalse(model.diagnostics)
            self.assertIn("Negative particle radius [m]", model.required_parameters)
            self.assertIn("Voltage [V]", model.exposed_fields)
            trace = Simulator(
                SimulationSpec(
                    model=model.spec,
                    experiment=program(),
                    requested_fields=("Voltage [V]", "Current [A]"),
                )
            ).solve()
            np.testing.assert_allclose(trace.fields["Current [A]"], [-1, 0, 2, 2, 2], atol=1e-10)
            self.assertTrue(np.all((trace.voltage_v > 2.5) & (trace.voltage_v < 4.3)))
        bad = ModelSpec(options=LithiumIonModelOptions(thermal="unknown"))
        self.assertEqual(inspect_pybamm_model(bad).diagnostics[0].code, "incompatible_model")
        with self.assertRaises(SimulationError):
            Simulator(SimulationSpec(model=bad, experiment=program()))

    def test_narrow_pulse_between_long_rests(self) -> None:
        p = ProtocolProgram(
            protocol_id="short",
            revision=1,
            time_s=(0, 499, 500, 501, 1000),
            current_a=(0, 0, -5, 0, 0),
        )
        capacity = "Discharge capacity [A.h]"
        trace = Simulator(
            SimulationSpec(experiment=p, requested_fields=("Voltage [V]", capacity))
        ).solve()
        self.assertAlmostEqual(trace.fields[capacity][-1] * 3600, 5.0, delta=1e-4)

    def test_early_cutoff_is_not_extrapolated(self) -> None:
        profile = ProtocolProgram(
            protocol_id="long", revision=1, time_s=(0, 8000), current_a=(-5.0, -5.0)
        )
        with self.assertRaisesRegex(SimulationError, "incomplete trajectory"):
            Simulator(SimulationSpec(experiment=profile)).solve()

    def test_log_derivatives_and_recovery(self) -> None:
        sim = Simulator(SimulationSpec(experiment=program()), ("R_n", "D_p"))
        q = np.array([0.07, -0.09])
        self.assertLess(max(check_derivatives(sim, q, SensitivitySpec())), 0.01)
        v = sim.solve(q).voltage_v
        fit = fit_parameters(
            sim.response, v, sim.reference, ParameterFitSpec(starts=((0.0, 0.0), (0.12, -0.12)))
        )
        np.testing.assert_allclose([x.log_ratio for x in fit.estimates], q, atol=0.001)
        self.assertAlmostEqual(
            fit.estimates[0].parameter.value / sim.reference[0].value, np.exp(0.07), places=4
        )

    def test_rank_deficiency_and_failed_starts(self) -> None:
        s = screen(np.ones((1, 2)), SensitivitySpec(noise_sd_v=0.1))
        self.assertEqual(len(s.unresolved_directions), 1)
        self.assertIsNone(s.log_standard_errors)
        np.testing.assert_allclose(s.fisher, np.ones((2, 2)) * 100)

        def broken(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            raise SimulationError("cutoff")

        ref = (ScalarParameter(parameter_id="R_n", value=1e-6, unit="m"),)
        fit = fit_parameters(broken, np.ones(2), ref, ParameterFitSpec(starts=((0.0,), (0.1,))))
        self.assertFalse(fit.estimates)
        self.assertEqual([a.failure for a in fit.attempts], ["cutoff", "cutoff"])

    def test_complex_fit_and_wrong_sign(self) -> None:
        f = np.logspace(-3, 3, 40)
        z = 0.03 + 0.015 / (1 + 2j * np.pi * f * 2)
        fit = fit_impedance(f, z.real, z.imag, ImpedanceFitSpec()).fit
        self.assertAlmostEqual(fit.r0_ohm, 0.03, places=8)
        self.assertAlmostEqual(fit.r1_ohm, 0.015, places=8)
        self.assertAlmostEqual(fit.tau_s, 2.0, places=7)
        self.assertAlmostEqual(fit.capacitance_f, 2 / 0.015, places=6)
        self.assertIsNone(fit_impedance(f, z.real, -z.imag, ImpedanceFitSpec()).fit)
        self.assertIsNone(fit_impedance(f[-6:], z.real[-6:], z.imag[-6:], ImpedanceFitSpec()).fit)


@unittest.skipUnless(SIM, "install the simulation extra")
class ModelingToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write_synthetic_database(self.root / "catalog", cells_per_design=1, aging_cycles=2)
        self.repo = LocalParquetRepository(self.root / "catalog")
        self.registry = build_default_registry(
            repo=self.repo,
            modeling=True,
            artifact_store=LocalArtifactStore(self.root),
            code_revision="test",
        )

    def test_simulation_to_fit_workflow(self) -> None:
        request = {
            "simulation": {"experiment": program().model_dump(mode="json")},
            "coordinates": ["R_n"],
        }
        spec = WorkflowSpec(
            workflow_id="recovery",
            objective="fit simulated voltage",
            nodes=(
                dict(
                    node_id="sim", tool_name="simulate_cell", tool_version="1.0", arguments=request
                ),
                dict(
                    node_id="fit",
                    tool_name="fit_cell",
                    tool_version="1.0",
                    arguments=request | {"fit": {"starts": [[0.08]]}},
                    depends_on=["sim"],
                    bindings=[
                        {
                            "target_field": "observations_v",
                            "source": {"node_id": "sim", "field_path": "voltage_v"},
                        }
                    ],
                ),
            ),
        )
        result = execute_workflow(compile_workflow(spec, self.registry), registry=self.registry)
        self.assertEqual(result.run.status, "completed", result.run.diagnostics)
        artifact = result.node_outputs["sim"]["artifacts"][0]
        data = (self.root / artifact["uri"]).read_bytes()
        self.assertEqual(sha256(data).hexdigest(), artifact["content_sha256"])
        self.assertIn(b"dV_dlog_R_n_v", data)
        self.assertAlmostEqual(
            result.node_outputs["fit"]["fit"]["estimates"][0]["log_ratio"], 0.0, places=4
        )

    def test_spectrum_provenance(self) -> None:
        for dataset in self.repo.list_datasets(protocol_family="eis"):
            result = call_mcp_tool(
                self.registry,
                "analyze_impedance",
                {"dataset": {"dataset_id": dataset.dataset_id, "revision": 1}},
            )
            self.assertEqual(result["status"], "success")
            self.assertLess(result["fit"]["rmse_ohm"], 1e-8)
            self.assertEqual(
                result["provenance"]["input_datasets"], [dataset.model_dump(mode="json")]
            )

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "install MCP extra")
    def test_live_modeling_tool(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def run() -> None:
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "battery.tools.mcp_server", str(self.root / "catalog"), "--modeling"],
                env={**os.environ, "PYBAMM_DISABLE_TELEMETRY": "true"},
            )
            async with stdio_client(params) as streams, ClientSession(*streams) as session:
                await session.initialize()
                names = {t.name for t in (await session.list_tools()).tools}
                self.assertTrue(
                    {"fit_cell", "inspect_pybamm_model", "simulate_cell", "analyze_impedance"}
                    <= names
                )
                result = await session.call_tool(
                    "simulate_cell",
                    {"simulation": {"experiment": program().model_dump(mode="json")}},
                )
                self.assertFalse(result.is_error, result.content)
                self.assertEqual(len(result.structured_content["voltage_v"]), 5)
                self.assertTrue({"describe_predictor", "predict_cell"} <= names)
                from battery.domain.provenance import serialize_resolved_config
                from battery.tools.cell import CalibrationResult, calibration_example

                request = calibration_example()
                payload = request.model_dump(mode="json", exclude_unset=True)
                fitted = await session.call_tool("calibrate_cell", payload)
                self.assertFalse(fitted.is_error)
                curve_result = CalibrationResult.model_validate(fitted.structured_content)
                self.assertEqual(json.loads(fitted.content[0].text), fitted.structured_content)
                self.assertEqual(curve_result.status, "success")
                self.assertAlmostEqual(curve_result.curve.capacity_ah, 5)
                self.assertEqual(
                    curve_result.provenance.resolved_config_sha256,
                    serialize_resolved_config(request)[1],
                )
                payload["slow"]["time_s"] = [t / 2 for t in request.slow.time_s]
                failed = await session.call_tool("calibrate_cell", payload)
                self.assertFalse(failed.is_error)
                failure = CalibrationResult.model_validate(failed.structured_content)
                self.assertEqual(failure.status, "not_applicable")
                self.assertIsNone(failure.curve)
                self.assertEqual(failure.diagnostics[0].code, "calibration_failed")
                payload["slow"]["current_a"][0] = 0.5
                self.assertTrue((await session.call_tool("calibrate_cell", payload)).is_error)
                card = await session.call_tool("describe_predictor", {})
                self.assertFalse(card.is_error, card.content)
                particle = await session.call_tool(
                    "predict_particle", {"mode": "hybrid", "time_s": [0, 600], "current_a": [0, 0]}
                )
                self.assertFalse(particle.is_error, particle.content)
                self.assertEqual(particle.structured_content["prediction"]["used"], "hybrid")
                self.assertIn("calibrate_cell", names)
                calibrated = await session.call_tool(
                    "predict_cell", card.structured_content["calibrated_example"]
                )
                self.assertFalse(calibrated.is_error, calibrated.content)
                self.assertEqual(
                    calibrated.structured_content["prediction"]["applied_calibration"]["cell_id"],
                    "LGM50_cell02",
                )
                transport = await session.call_tool(
                    "predict_cell", card.structured_content["transport_example"]
                )
                self.assertFalse(transport.is_error, transport.content)
                self.assertEqual(transport.structured_content["prediction"]["used"], "spme_hybrid")
                self.assertEqual(
                    transport.structured_content["weights_sha256"],
                    card.structured_content["transport_weights_sha256"],
                )
                for tool, key, expected in (
                    ("predict_confident", "confidence_example", "spme_data"),
                    ("predict_measured", "measured_example", "dynamic"),
                ):
                    self.assertIn(tool, names)
                    served = await session.call_tool(tool, card.structured_content[key])
                    self.assertFalse(served.is_error, served.content)
                    self.assertEqual(served.structured_content["prediction"]["used"], expected)
                invalid = dict(
                    card.structured_content["measured_example"], allow_extrapolation=True
                )
                self.assertTrue((await session.call_tool("predict_measured", invalid)).is_error)
                packet = {
                    "parameters": {"initial_soc": 0.55},
                    "time_s": [0, 5],
                    "current_a": [0, -1],
                }
                first = await session.call_tool("advance_cell", packet)
                self.assertFalse(first.is_error, first.content)
                packet.update(
                    previous=first.structured_content["checkpoint"],
                    time_s=[5, 10],
                    current_a=[-1, 0],
                )
                next_packet = await session.call_tool("advance_cell", packet)
                self.assertFalse(next_packet.is_error, next_packet.content)
                self.assertEqual(next_packet.structured_content["trace"]["time_s"], [10])
                example = card.structured_content["example"]
                example["max_spread_mv"] = 0
                result = await session.call_tool("predict_cell", example)
                self.assertFalse(result.is_error, result.content)
                prediction = result.structured_content["prediction"]
                self.assertEqual(prediction["used"], "spme")
                self.assertEqual(prediction["fallback_reasons"], ["ensemble_spread"])
                for tool, fixture in (
                    ("replay_cell", "replay"),
                    ("fit_particle_radii", "fit-radii"),
                ):
                    payload = json.loads(
                        (
                            Path(__file__).resolve().parents[1]
                            / "battery/tools/examples"
                            / f"{fixture}.json"
                        ).read_text()
                    )
                    measured = await session.call_tool(tool, payload)
                    self.assertFalse(measured.is_error, measured.content)
                    self.assertEqual(measured.structured_content["status"], "success")

        asyncio.run(run())
