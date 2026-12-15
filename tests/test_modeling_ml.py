"""Small deterministic CPU fixtures for the transfer experiment."""

import importlib.util
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

ML = all(importlib.util.find_spec(p) for p in ("torch", "pybamm"))
if ML:
    import numpy as np
    import torch

    from battery.data.adapters.parquet import LocalArtifactStore
    from battery.domain.parameter import ParameterEstimate, ScalarParameter
    from battery.domain.protocol import ProtocolProgram
    from battery.ml.datasets import MLDatasetManifest, SplitSpec, Trajectories, fit_preprocessing
    from battery.ml.pilot import PilotSpec, Recovery, compare
    from battery.ml.training import ModelArtifact, evaluate, surrogate_response, train
    from battery.simulation.inference import FitAttempt, ParameterFitResult
    from battery.simulation.models import SimulationSpec
    from battery.tools.prediction import load_operator, read_verified
    from benchmarks.modeling import _arrays, _record


@unittest.skipUnless(ML, "install the ml extra")
class TransferTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.data = Trajectories(
            np.arange(5.0),
            rng.random((5, 5)),
            rng.random((5, 4)),
            3 + rng.random((5, 5)),
            rng.random((5, 5, 4)),
            np.arange(5),
        )
        self.split = SplitSpec(seed=3, train=(0, 1, 2, 3), test=(4,))
        self.a, self.b = PilotSpec(epochs=3).training(self.split, 5)

    def test_split_rejects_leakage_and_preprocessing_excludes_test_rows(self) -> None:
        with self.assertRaises(ValidationError):
            SplitSpec(seed=3, train=(1, 2), test=(2, 3))
        before = fit_preprocessing(self.data, self.split)
        self.data.voltage_v[4] *= 100
        self.data.jacobian_v[4] *= 100
        self.assertEqual(before, fit_preprocessing(self.data, self.split))
        for field in ("program", "current_a", "q"):
            array = getattr(self.data, field)
            saved = array[4].copy()
            array[4] = array[0]
            with self.assertRaisesRegex(ValueError, "leakage"):
                self.data.validate_split(self.split)
            array[4] = saved

    def test_matched_losses_and_autodiff(self) -> None:
        a = train(self.data, self.split, self.a)
        b = train(self.data, self.split, self.b)
        repeat = train(self.data, self.split, self.b)
        self.assertEqual(self.a.model, self.b.model)
        self.assertEqual(self.a.seed, self.b.seed)
        self.assertNotEqual(a.final_loss, b.final_loss)
        self.assertEqual(b.final_loss, repeat.final_loss)
        self.assertGreater(evaluate(a.model, self.data, 4, 0.001).jacobian_relative_error, 0)
        response = surrogate_response(b.model, self.data.current_a[4], self.data.time_s)
        q = self.data.q[4]
        v, j = response(q)
        self.assertEqual(v.shape, (5,))
        for direction, col in zip(np.eye(4), j.T, strict=True):
            h = 1e-5
            fd = (response(q + h * direction)[0] - response(q - h * direction)[0]) / (2 * h)
            np.testing.assert_allclose(fd, col, atol=1e-9)

    def test_round_trip_and_corruption(self) -> None:
        run = train(self.data, self.split, self.b)
        programs = tuple(
            SimulationSpec(
                experiment=ProtocolProgram(
                    protocol_id=str(i), revision=1, time_s=self.data.time_s, current_a=current
                )
            )
            for i, current in enumerate(self.data.current_a)
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalArtifactStore(root)
            dataset = MLDatasetManifest(
                dataset_id="small",
                split=self.split,
                simulations=programs,
                reference=tuple(
                    ScalarParameter(parameter_id=str(i), unit="m", value=1) for i in range(4)
                ),
                samples=_arrays(store, "samples", vars(self.data)),
            )
            with np.load(
                BytesIO(read_verified(root, dataset.samples)), allow_pickle=False
            ) as archive:
                Trajectories(**archive).validate_manifest(dataset)
            weights = _arrays(
                store, "weights", {k: v.numpy() for k, v in run.model.state_dict().items()}
            )
            artifact = ModelArtifact(
                training_id="fit",
                spec=self.b,
                weights=weights,
                preprocessing=run.model.scale,
                dataset_manifest=_record(store, "manifest", dataset),
                elapsed_s=0,
                final_loss=run.final_loss,
            )
            ref = _record(store, "model", artifact)
            loaded = load_operator(root, ref)
            self.assertTrue(
                all(
                    torch.equal(v, loaded.model.state_dict()[k])
                    for k, v in run.model.state_dict().items()
                )
            )
            with self.assertRaisesRegex(ValueError, "time grid"):
                loaded.response(
                    ProtocolProgram(
                        protocol_id="other", revision=1, time_s=(0, 1), current_a=(0, 1)
                    )
                )
            (root / weights.uri).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_operator(root, ref)

    def test_no_unpaired_improvement_or_extra_failures(self) -> None:
        def fit(q: float | None) -> ParameterFitResult:
            estimates = (
                ()
                if q is None
                else (
                    ParameterEstimate(
                        log_ratio=q,
                        parameter=ScalarParameter(parameter_id="R_n", unit="m", value=np.exp(q)),
                    ),
                )
            )
            return ParameterFitResult(
                attempts=(FitAttempt(start=(0.0,), failure="failed" if q is None else None),),
                estimates=estimates,
                diagnostics=(),
                elapsed_s=0,
            )

        def recovery(b: float | None) -> Recovery:
            return Recovery(
                row=1,
                noise_sd_v=0.0,
                truth=(0.0,),
                fits={"A": fit(0.1), "B": fit(b), "SPMe": fit(0)},
            )

        good = recovery(0.089)
        self.assertTrue(compare((good,), PilotSpec()).passed)
        self.assertFalse(compare((recovery(0.091),), PilotSpec()).passed)
        self.assertFalse(compare((good, recovery(None)), PilotSpec()).passed)
        self.assertFalse(compare((recovery(None),), PilotSpec()).passed)
