"""Stateful SPMe adapter parity and failure semantics."""

import importlib.util
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

SIM = importlib.util.find_spec("pybamm") is not None
if SIM:
    import numpy as np

    from battery.tools.cell import TRANSPORT_EXAMPLE, predict_cell
    from battery.tools.transport_stream import EXAMPLE, StreamRequest, advance_cell


@unittest.skipUnless(SIM, "install simulation extra")
class StreamAdapterTests(unittest.TestCase):
    def test_matches_nominal_and_surfaces(self) -> None:
        reference = predict_cell(
            TRANSPORT_EXAMPLE.model_copy(update={"include_fields": True})
        ).prediction
        request = StreamRequest(
            parameters=EXAMPLE.parameters,
            time_s=TRANSPORT_EXAMPLE.time_s,
            current_a=TRANSPORT_EXAMPLE.current_a,
            include_electrolyte=True,
        )
        result = advance_cell(request)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.diagnostics[0].code, "uncalibrated_stream")
        self.assertEqual(result.provenance.tool_name, "advance_cell")
        take = np.array(request.time_s, int) // 5
        trace = result.trace
        np.testing.assert_allclose(
            np.asarray(trace.voltage_v)[take], reference.voltage_v, atol=1e-12, rtol=0
        )
        negative, positive, *salt = list(reference.concentrations_mol_m3.values())
        for values, expected in (
            (trace.negative_surface_mol_m3, negative),
            (trace.positive_surface_mol_m3, positive),
        ):
            np.testing.assert_allclose(np.asarray(values)[take], np.asarray(expected)[:, 0])
        np.testing.assert_allclose(
            np.asarray(trace.electrolyte_mol_m3)[take], np.concatenate(salt, axis=1)
        )
        self.assertGreater(max(trace.voltage_std_mv), 0)

    def test_no_silent_restart(self) -> None:
        result = advance_cell(EXAMPLE)
        self.assertIsNone(result.trace.electrolyte_mol_m3)
        bad = StreamRequest(
            parameters=EXAMPLE.parameters,
            time_s=(120, 125),
            current_a=(-1, 0),
            previous=result.checkpoint,
            mode="spme_data",
        )
        rejected = advance_cell(bad)
        self.assertEqual(rejected.status, "not_applicable")
        self.assertIsNone(rejected.checkpoint)
        self.assertIsNone(rejected.trace)
        with patch(
            "battery.tools.transport_stream.advance", side_effect=RuntimeError("invalid state")
        ):
            failed = advance_cell(EXAMPLE)
            self.assertEqual(failed.status, "not_applicable")
            self.assertIsNone(failed.checkpoint)
        with patch("battery.tools.ensemble.TRANSPORT_SHA256", "invalid"):
            failed = advance_cell(EXAMPLE)
            self.assertEqual(failed.diagnostics[0].code, "ensemble_unavailable")
            self.assertIsNone(failed.checkpoint)

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "install api extra")
    def test_sdk_cli_http_round_trip(self) -> None:
        from fastapi.testclient import TestClient

        from battery.tools.api import app

        cli = [sys.executable, "-m", "battery.tools.predict"]
        raw = subprocess.check_output([*cli, "--stream-example"])
        result = json.loads(subprocess.check_output([*cli, "--stream", "-"], input=raw))
        self.assertEqual(result["trace"], advance_cell(EXAMPLE).trace.model_dump(mode="json"))
        packet = json.loads(raw)
        packet.update(previous=result["checkpoint"], time_s=[120, 125], current_a=[-1, 0])
        client = TestClient(app)
        reply = client.post("/v1/streams", json=packet)
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.json()["trace"]["time_s"], [125])
        packet["previous"]["time_s"] = 125
        self.assertEqual(client.post("/v1/streams", json=packet).status_code, 422)
