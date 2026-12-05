"""Tests for plumetwin.assimilate (calibration, twin state, forecast)."""

import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from plumetwin.assimilate import (
    MonitoringRound,
    TwinState,
    assimilate,
    calibrate,
    forecast,
    load_state,
)
from plumetwin.sitedata import regular_axes
from plumetwin.transport import SiteFrame, TransportParameters, concentration_at_site_points

FRAME = SiteFrame(source_x=20.0, source_y=50.0, flow_direction_deg=10.0)
TRUTH = TransportParameters(
    source_concentration=10.0,
    velocity=0.10,
    alpha_x=6.0,
    alpha_y=0.6,
    alpha_z=0.05,
    source_width=10.0,
    source_thickness=3.0,
    retardation=1.2,
    decay_rate=0.0015,
)
PRIOR = TRUTH.with_values(source_concentration=4.0, velocity=0.05, decay_rate=0.0005)
TIMES = (400.0, 900.0, 1800.0)


def synthetic_rounds(sigma: float, seed: int = 11) -> list[MonitoringRound]:
    """Noisy synthetic monitoring rounds generated from TRUTH."""
    rng = np.random.default_rng(seed)
    along = np.array([2, 10, 20, 35, 50, 70, 90, 115, 20, 20, 45, 45, 80, 80, 110], dtype=float)
    across = np.array([0, 0, 0, 0, 0, 0, 0, 0, 6, -6, 9, -9, 12, -12, 15], dtype=float)
    x, y = FRAME.to_site(along, across)
    rounds = []
    for number, time in enumerate(TIMES, start=1):
        clean = concentration_at_site_points(x, y, time, TRUTH, FRAME)
        noisy = np.maximum(clean * rng.lognormal(0.0, sigma, size=x.size), 1e-3)
        wells = pd.DataFrame(
            {"well_id": [f"MW-{i}" for i in range(x.size)], "x": x, "y": y, "concentration": noisy}
        )
        rounds.append(MonitoringRound(wells, time, label=f"round {number}"))
    return rounds


class CalibrationTests(unittest.TestCase):
    def test_recovers_parameters_from_noise_free_data(self):
        state = TwinState("test", FRAME, PRIOR)
        _, result = assimilate(state, synthetic_rounds(sigma=0.0))
        for name in ("source_concentration", "velocity", "decay_rate"):
            self.assertAlmostEqual(result.fitted[name] / getattr(TRUTH, name), 1.0, delta=0.02)
        self.assertLess(result.rmse_ln_after, 0.02)

    def test_recovers_parameters_from_noisy_data_within_tolerance(self):
        state = TwinState("test", FRAME, PRIOR)
        new_state, result = assimilate(state, synthetic_rounds(sigma=0.15))
        self.assertTrue(result.success)
        self.assertLess(result.rmse_ln_after, result.rmse_ln_before)
        self.assertLess(result.rmse_ln_after, 0.3)
        for name in ("source_concentration", "velocity", "decay_rate"):
            truth = getattr(TRUTH, name)
            self.assertAlmostEqual(result.fitted[name] / truth, 1.0, delta=0.25, msg=name)
            low, high = result.ci[name]
            self.assertLess(low, result.fitted[name])
            self.assertGreater(high, result.fitted[name])
            self.assertFalse(result.at_bound[name])
            self.assertEqual(getattr(new_state.params, name), result.fitted[name])

    def test_fitting_a_subset_keeps_other_parameters_fixed(self):
        rounds = synthetic_rounds(sigma=0.0)
        state = TwinState("test", FRAME, TRUTH.with_values(source_concentration=3.0))
        new_state, result = assimilate(state, rounds, fit=["source_concentration"])
        self.assertEqual(list(result.fitted), ["source_concentration"])
        self.assertAlmostEqual(result.fitted["source_concentration"], 10.0, delta=0.05)
        self.assertEqual(new_state.params.velocity, TRUTH.velocity)
        self.assertEqual(new_state.params.decay_rate, TRUTH.decay_rate)

    def test_bounds_are_respected_and_flagged(self):
        rounds = synthetic_rounds(sigma=0.0)
        state = TwinState("test", FRAME, TRUTH.with_values(source_concentration=3.0))
        _, result = assimilate(
            state, rounds, fit=["source_concentration"], bounds={"source_concentration": (1.0, 5.0)}
        )
        self.assertAlmostEqual(result.fitted["source_concentration"], 5.0, places=6)
        self.assertTrue(result.at_bound["source_concentration"])
        self.assertIsNone(result.ci["source_concentration"])

    def test_calibrate_accepts_arrays_directly(self):
        rounds = synthetic_rounds(sigma=0.0)
        wells = rounds[2].wells
        result = calibrate(
            TRUTH.with_values(source_concentration=5.0),
            FRAME,
            wells["x"].to_numpy(),
            wells["y"].to_numpy(),
            TIMES[2],
            wells["concentration"].to_numpy(),
            fit=["source_concentration"],
        )
        self.assertAlmostEqual(result.fitted["source_concentration"], 10.0, delta=0.05)

    def test_invalid_requests_rejected(self):
        rounds = synthetic_rounds(sigma=0.0)
        state = TwinState("test", FRAME, PRIOR)
        with self.assertRaises(ValueError):
            assimilate(state, rounds, fit=["alpha_x"])
        with self.assertRaises(ValueError):
            assimilate(state, rounds, fit=[])
        with self.assertRaises(ValueError):
            assimilate(state, [])
        with self.assertRaises(ValueError):
            assimilate(state, rounds, floor=0.0)
        with self.assertRaises(ValueError):
            assimilate(state, rounds, bounds={"velocity": (1.0, 2.0)})
        with self.assertRaises(ValueError):
            assimilate(TwinState("test", FRAME, PRIOR.with_values(decay_rate=0.0)), rounds)
        with self.assertRaises(ValueError):
            assimilate(state, [MonitoringRound(rounds[0].wells, -5.0)])
        below = rounds[0].wells.assign(concentration=0.0)
        with self.assertRaises(ValueError):
            assimilate(state, [MonitoringRound(below, 400.0)])


class TwinStateTests(unittest.TestCase):
    def test_history_grows_and_input_state_is_unchanged(self):
        rounds = synthetic_rounds(sigma=0.1)
        state = TwinState("test", FRAME, PRIOR)
        first, _ = assimilate(state, rounds[:1], fit=["source_concentration", "velocity"])
        second, result = assimilate(first, rounds[:2], label="rounds 1-2")
        self.assertEqual(len(state.history), 0)
        self.assertEqual(state.params, PRIOR)
        self.assertEqual(len(first.history), 1)
        self.assertEqual(len(second.history), 2)
        record = second.history[-1]
        self.assertEqual(record["label"], "rounds 1-2")
        self.assertEqual(record["round_times_days"], [400.0, 900.0])
        self.assertEqual(record["rmse_ln_after"], result.rmse_ln_after)
        self.assertEqual(record["parameters_after"], second.params.to_dict())

    def test_save_and_load_round_trip(self):
        rounds = synthetic_rounds(sigma=0.1)
        state, _ = assimilate(TwinState("demo site", FRAME, PRIOR), rounds)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "state.json")
            state.save(path)
            loaded = load_state(path)
            with open(path, encoding="utf-8") as handle:
                raw = json.load(handle)
        self.assertEqual(loaded.params, state.params)
        self.assertEqual(loaded.frame, state.frame)
        self.assertEqual(loaded.site_name, "demo site")
        self.assertEqual(loaded.history, state.history)
        self.assertEqual(raw["units"], {"length": "m", "time": "day", "concentration": "mg/L"})

    def test_load_rejects_foreign_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "other.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"hello": "world"}, handle)
            with self.assertRaises(ValueError):
                load_state(path)


class ForecastTests(unittest.TestCase):
    def test_plume_grows_towards_steady_state(self):
        state = TwinState("test", FRAME, TRUTH)
        x, y = regular_axes(0.0, 300.0, 0.0, 160.0, 151, 81)
        steps = forecast(state, [200.0, 800.0, 3000.0, 20000.0], 0.01, x, y, porosity=0.3, thickness=3.0)
        self.assertEqual([time for time, _ in steps], [200.0, 800.0, 3000.0, 20000.0])
        lengths = [plume.length_m for _, plume in steps]
        masses = [plume.dissolved_mass_kg for _, plume in steps]
        self.assertTrue(lengths[0] < lengths[1] < lengths[2])
        self.assertTrue(masses[0] < masses[1] < masses[2])
        self.assertAlmostEqual(lengths[3] / lengths[2], 1.0, delta=0.05)
        for _, plume in steps:
            self.assertEqual(plume.flow_direction_deg, FRAME.flow_direction_deg)

    def test_invalid_times_rejected(self):
        state = TwinState("test", FRAME, TRUTH)
        x, y = regular_axes(0.0, 100.0, 0.0, 100.0, 11, 11)
        with self.assertRaises(ValueError):
            forecast(state, [], 0.01, x, y)
        with self.assertRaises(ValueError):
            forecast(state, [-1.0], 0.01, x, y)


if __name__ == "__main__":
    unittest.main()
