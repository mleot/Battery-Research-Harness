"""Prospective label discipline, committee scoring and active sampling evidence."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ML = importlib.util.find_spec("pybamm") and importlib.util.find_spec("torch")
if ML:
    import numpy as np

    from battery.ml.active_sampling import (
        METRICS,
        Pool,
        acquire,
        compare,
        disagreement,
        evaluate,
        label,
    )
    from battery.ml.operator_zoo import build_model
    from battery.ml.spme_dynamics import TIMES
    from benchmarks import active_sampling as study


@unittest.skipUnless(ML, "install ml extra")
class ActiveSamplingTests(unittest.TestCase):
    def test_distance_updates_and_budget(self) -> None:
        currents = np.broadcast_to(np.array([0, 4, 3.99, -3])[:, None], (4, len(TIMES)))
        pool = Pool(currents, np.tile([0.55, 25], (4, 1)))
        spread = np.array([1, 0.99, 0.75])
        self.assertEqual(acquire(pool, spread, 2, 0), [1, 2])
        # Once 4 A is selected, another near-duplicate is less useful.
        self.assertEqual(acquire(pool, spread, 2), [1, 3])
        self.assertEqual(acquire(pool, np.zeros(3), 3, 0), [1, 2, 3])
        self.assertEqual(acquire(pool, np.zeros(3), 2, 1), [1, 3])
        for bad in (np.ones(4), np.array([np.nan, 1]), np.array([-1, 2])):
            with self.assertRaises(ValueError):
                acquire(pool, bad, 2)
        for count in (0, 4):
            with self.assertRaises(ValueError):
                acquire(pool, spread, count)
        with self.assertRaises(ValueError):
            label(pool, [2, 2])

    def test_disagreement_units_without_reference(self) -> None:
        pool = Pool.draw(2, 135)
        with (
            patch("battery.ml.active_sampling.reference", side_effect=AssertionError),
            patch("battery.ml.active_sampling.Drive.predict") as predict,
        ):
            predict.side_effect = [(np.full(len(TIMES), x), None) for x in (3.501, 3.499)]
            np.testing.assert_allclose(disagreement(pool, 1, (1, 2)), [1.0])

    def test_real_pybamm_reference_and_no_substitution(self) -> None:
        pool = Pool.draw(1, 310)
        truth = label(pool, [0])
        committee = (build_model("deeponet", 8, 17),)
        row = evaluate(pool, truth, committee)
        self.assertEqual(row["failures"], [])
        voltage, salt = pool.drive(0).predict(committee[0])
        self.assertAlmostEqual(
            row["metrics"]["voltage_rmse_mv"], 1000 * np.sqrt(np.mean((voltage - truth[0][1]) ** 2))
        )
        self.assertAlmostEqual(
            row["metrics"]["salt_rmse_mol_m3"], 1000 * np.sqrt(np.mean((salt - truth[0][0]) ** 2))
        )
        with patch("battery.ml.active_sampling.Drive.predict", side_effect=ValueError("cutoff")):
            failed = evaluate(pool, truth, committee)
        self.assertIsNone(failed["metrics"])
        self.assertEqual(failed["failures"][0]["index"], 0)
        self.assertFalse(compare([dict(active=row, random=failed)])["active_wins"])

    def test_commit_both_plans_before_candidate_labels_and_test_last(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp) / "pilot"
            plan = root / "proposals.json"
            trained = []

            def oracle(pool: Pool, indices: list[int]) -> dict:
                if len(pool.current_a) == study.TEST:
                    self.assertEqual(len(trained), 3 * len(study.POOL_SEEDS))
                elif not plan.exists():
                    self.assertEqual(indices, list(range(study.INITIAL)))
                else:
                    design = json.loads(plan.read_text())
                    self.assertEqual(len(design["proposals"]), len(study.POOL_SEEDS))
                    proposal = design["proposals"][(len(trained) - len(study.POOL_SEEDS)) // 2]
                    self.assertEqual(indices, sorted(set(proposal["active"] + proposal["random"])))
                return dict.fromkeys(indices)

            def fit(pool: Pool, labels: dict, seeds: tuple[int, ...], steps: int) -> tuple:
                trained.append(list(labels))
                return ()

            with (
                patch.object(study, "label", oracle),
                patch.object(study, "train_committee", fit),
                patch.object(study, "disagreement", return_value=np.arange(study.CANDIDATES)),
                patch.object(
                    study,
                    "evaluate",
                    return_value=dict(failures=[], metrics=dict.fromkeys(METRICS, 1.0)),
                ),
            ):
                study.run(root, budget=3)
            proposals = json.loads(plan.read_text())["proposals"]
            self.assertEqual(
                trained[len(proposals) :],
                [row["initial"] + row[arm] for row in proposals for arm in ("active", "random")],
            )

    def test_replay_proposals_and_scores(self) -> None:
        path = Path(__file__).resolve().parents[1] / "docs/evidence/active-sampling.json"
        report = json.loads(path.read_text())
        design = report["design"]
        n = design["initial"]
        size = design["candidates"]
        solves = 0
        for row in design["proposals"]:
            pool = Pool.draw(n + size, row["seed"])
            active = acquire(
                pool, np.array(row["spread_mv"]), design["budget"], design["diversity"]
            )
            self.assertEqual(active, row["active"])
            random = np.random.default_rng(row["seed"] + 2).choice(
                size, design["budget"], replace=False
            )
            self.assertEqual((n + random).tolist(), row["random"])
            solves += n + len(set(row["active"] + row["random"]))
        self.assertEqual(solves, report["training_solves"])
        for pair in report["results"]:
            for row in pair.values():
                for key in METRICS:
                    errors = row["by_profile"][key]
                    self.assertEqual(len(errors), design["test_count"])
                    self.assertAlmostEqual(np.sqrt(np.mean(np.square(errors))), row["metrics"][key])
        self.assertEqual(compare(report["results"]), report["summary"])
