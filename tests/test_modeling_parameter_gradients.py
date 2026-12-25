"""Opt-in balancing and gradient traces for voltage versus log-parameter labels."""

import importlib.util
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ML = all(importlib.util.find_spec(p) is not None for p in ("pybamm", "torch"))
if ML:
    import numpy as np
    import torch

    from battery.ml.anchored import OperatorStudy, TrainingSet, train_operator
    from battery.ml.balancing import METHODS
    from battery.ml.parameter_gradients import summarize
    from battery.simulation.parameters import COORDINATES
    from benchmarks.parameter_gradients import verified_training


@unittest.skipUnless(ML, "install ml extra")
class ParameterGradientTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(441)
        self.inputs = TrainingSet(
            rng.normal(size=(6, 7)),
            rng.uniform(-0.25, 0.25, (6, 4)),
            rng.normal(size=(6, 7)),
            rng.normal(size=(6, 7, 4)),
        )
        self.spec = OperatorStudy(epochs=4)

    def test_fixed_instrumentation_preserves_original_updates(self) -> None:
        model = train_operator(self.inputs, self.spec, derivatives=True, device="cpu")
        for split in (False, True):
            with self.subTest(split=split):
                history = []
                diagnostic = train_operator(
                    self.inputs,
                    self.spec,
                    derivatives=True,
                    device="cpu",
                    history=history,
                    record_every=2,
                    by_coordinate=split,
                )
                self.assertEqual([r["step"] for r in history], [0, 2, 3])
                for p, q in zip(model.parameters(), diagnostic.parameters(), strict=True):
                    torch.testing.assert_close(p, q, rtol=0, atol=0)
                names = COORDINATES if split else ("jacobian",)
                self.assertEqual(set(history[0]["losses"]), {"voltage", *names})
                self.assertAlmostEqual(
                    sum(history[0]["weights"][k] for k in names), self.spec.slope_weight
                )
                self.assertTrue(all(history[0]["norms"][k] > 0 for k in names))
                json.dumps(history, allow_nan=False)

    def test_all_policies_are_sampling_invariant(self) -> None:
        for name in METHODS:
            with self.subTest(name=name):
                history = []
                options = dict(
                    device="cpu", derivatives=True, by_coordinate=True, balance_method=name
                )
                a = train_operator(self.inputs, self.spec, history=history, **options)
                b = train_operator(self.inputs, self.spec, **options)
                for p, q in zip(a.parameters(), b.parameters(), strict=True):
                    torch.testing.assert_close(p, q, rtol=0, atol=0)
                self.assertEqual(set(summarize(history)), set(COORDINATES))
                if name == "curriculum":
                    self.assertEqual(history[0]["weights"]["voltage"], 0)
                    self.assertEqual(summarize(history)["D_n"]["active"], 3)

    def test_inactive_and_undefined_directions_do_not_count(self) -> None:
        def row(weight: float, cosine: float | None) -> dict:
            return dict(
                weights={"voltage": weight, "D_p": 0.5},
                norms={"voltage": 2, "D_p": 8},
                cosines={"voltage": {"D_p": cosine}},
            )

        inactive = [row(0, -1), row(1, None)]
        self.assertIsNone(summarize(inactive)["D_p"]["median_cosine"])
        result = summarize([*inactive, row(1, -0.25), row(1, 0.75)])["D_p"]
        self.assertEqual(
            result, dict(active=2, opposed=1, median_cosine=0.25, median_weighted_norm_ratio=2.0)
        )

    def test_nonfinite_targets_and_weights_fail_closed(self) -> None:
        for trace in (None, []):
            for name in ("residual_mv", "derivative_mv"):
                broken = replace(
                    self.inputs, **{name: np.full_like(getattr(self.inputs, name), np.nan)}
                )
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    train_operator(broken, self.spec, derivatives=True, device="cpu", history=trace)
            invalid = self.spec.model_copy(update={"slope_weight": float("inf")})
            with self.assertRaisesRegex(ValueError, "weight"):
                train_operator(self.inputs, invalid, derivatives=True, device="cpu", history=trace)

        def poison(optimizer: torch.optim.AdamW, *args: object, **kwargs: object) -> None:
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].fill_(float("nan"))

        with (
            patch.object(torch.optim.AdamW, "step", poison),
            self.assertRaisesRegex(ValueError, "parameters"),
        ):
            train_operator(
                self.inputs, OperatorStudy(epochs=1), derivatives=True, device="cpu", history=[]
            )

    def test_control_and_invalid_shapes(self) -> None:
        history = []
        train_operator(self.inputs, self.spec, derivatives=False, device="cpu", history=history)
        self.assertEqual(summarize(history), {})
        with self.assertRaisesRegex(ValueError, "coordinate"):
            train_operator(
                self.inputs, self.spec, derivatives=False, device="cpu", by_coordinate=True
            )
        with self.assertRaisesRegex(ValueError, "interval"):
            train_operator(self.inputs, self.spec, derivatives=True, device="cpu", record_every=0)
        with self.assertRaisesRegex(ValueError, "Jacobian"):
            train_operator(
                replace(self.inputs, derivative_mv=self.inputs.derivative_mv[..., :1]),
                self.spec,
                derivatives=True,
                device="cpu",
            )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "damaged.zip"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "pinned"):
                verified_training(path)
