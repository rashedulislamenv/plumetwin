"""Tests for plumetwin.transport (Domenico solution)."""

import math
import unittest

import numpy as np
from scipy.special import erfc

from plumetwin.transport import (
    SiteFrame,
    TransportParameters,
    concentration,
    concentration_at_site_points,
    concentration_grid,
)


def make_params(**changes: float) -> TransportParameters:
    base = dict(
        source_concentration=10.0,
        velocity=0.1,
        alpha_x=5.0,
        alpha_y=0.5,
        alpha_z=0.05,
        source_width=10.0,
        source_thickness=3.0,
        retardation=1.0,
        decay_rate=0.0,
    )
    base.update(changes)
    return TransportParameters(**base)


class DomenicoTests(unittest.TestCase):
    def test_source_centre_long_time_equals_source_concentration(self):
        params = make_params()
        value = concentration(0.0, 0.0, 0.0, 1.0e6, params)
        self.assertAlmostEqual(float(value), params.source_concentration, places=6)

    def test_just_downgradient_of_source_is_close_to_source_concentration(self):
        params = make_params()
        value = float(concentration(0.01, 0.0, 0.0, 1.0e6, params))
        self.assertAlmostEqual(value / params.source_concentration, 1.0, places=3)

    def test_centreline_decreases_monotonically_downgradient(self):
        for decay in (0.0, 0.002):
            params = make_params(decay_rate=decay)
            x = np.linspace(0.0, 300.0, 301)
            values = concentration(x, 0.0, 0.0, 2000.0, params)
            self.assertTrue(np.all(np.diff(values) < 0), f"not monotonic for decay={decay}")

    def test_decay_reduces_concentration(self):
        x = np.linspace(1.0, 200.0, 50)
        without = concentration(x, 0.0, 0.0, 3000.0, make_params())
        with_decay = concentration(x, 0.0, 0.0, 3000.0, make_params(decay_rate=0.001))
        self.assertTrue(np.all(with_decay < without))

    def test_symmetric_in_y_and_z(self):
        params = make_params(decay_rate=0.0005)
        x = np.array([5.0, 40.0, 120.0])
        for offset in (1.0, 4.0, 12.0):
            np.testing.assert_allclose(
                concentration(x, offset, 0.5, 1500.0, params),
                concentration(x, -offset, 0.5, 1500.0, params),
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                concentration(x, 2.0, offset, 1500.0, params),
                concentration(x, 2.0, -offset, 1500.0, params),
                rtol=1e-12,
            )

    def test_concentration_increases_with_time(self):
        params = make_params(decay_rate=0.001)
        early = concentration(50.0, 0.0, 0.0, 200.0, params)
        late = concentration(50.0, 0.0, 0.0, 2000.0, params)
        self.assertLess(float(early), float(late))

    def test_zero_upgradient_and_at_time_zero(self):
        params = make_params()
        self.assertEqual(float(concentration(-5.0, 0.0, 0.0, 1000.0, params)), 0.0)
        self.assertEqual(float(concentration(5.0, 0.0, 0.0, 0.0, params)), 0.0)

    def test_source_plane_outside_source_is_zero(self):
        params = make_params()
        self.assertEqual(float(concentration(0.0, 20.0, 0.0, 1000.0, params)), 0.0)

    def test_retardation_rescales_time_without_decay(self):
        x = np.linspace(1.0, 150.0, 20)
        retarded = concentration(x, 1.0, 0.2, 2000.0, make_params(retardation=2.0))
        unretarded = concentration(x, 1.0, 0.2, 1000.0, make_params(retardation=1.0))
        np.testing.assert_allclose(retarded, unretarded, rtol=1e-12)

    def test_wide_source_reduces_to_one_dimensional_form(self):
        params = make_params(source_width=1.0e6, source_thickness=1.0e6)
        x = np.linspace(1.0, 200.0, 25)
        t = 800.0
        v, ax = params.velocity, params.alpha_x
        expected = 0.5 * params.source_concentration * erfc((x - v * t) / (2.0 * np.sqrt(ax * v * t)))
        np.testing.assert_allclose(concentration(x, 0.0, 0.0, t, params), expected, rtol=1e-9)

    def test_zero_transverse_dispersivity_gives_sharp_plume_edges(self):
        params = make_params(alpha_y=0.0, alpha_z=0.0)
        inside = float(concentration(50.0, 4.0, 1.0, 1.0e6, params))
        outside = float(concentration(50.0, 6.0, 1.0, 1.0e6, params))
        self.assertAlmostEqual(inside, params.source_concentration, places=6)
        self.assertEqual(outside, 0.0)

    def test_broadcasting_and_scalar_output(self):
        params = make_params()
        values = concentration(np.array([[10.0], [20.0]]), np.array([0.0, 1.0, 2.0]), 0.0, 500.0, params)
        self.assertEqual(values.shape, (2, 3))
        self.assertEqual(np.ndim(concentration(10.0, 0.0, 0.0, 500.0, params)), 0)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            make_params(velocity=0.0)
        with self.assertRaises(ValueError):
            make_params(retardation=0.5)
        with self.assertRaises(ValueError):
            make_params(decay_rate=-1.0)
        with self.assertRaises(ValueError):
            make_params(alpha_x=float("nan"))
        with self.assertRaises(ValueError):
            concentration(1.0, 0.0, 0.0, -1.0, make_params())
        with self.assertRaises(ValueError):
            concentration(float("inf"), 0.0, 0.0, 1.0, make_params())
        with self.assertRaises(ValueError):
            TransportParameters.from_dict({"velocity": 1.0})
        with self.assertRaises(ValueError):
            TransportParameters.from_dict({**make_params().to_dict(), "porosity": 0.3})

    def test_parameter_dict_round_trip(self):
        params = make_params(decay_rate=0.001, retardation=1.7)
        self.assertEqual(TransportParameters.from_dict(params.to_dict()), params)


class SiteFrameTests(unittest.TestCase):
    def test_round_trip_between_site_and_model_coordinates(self):
        frame = SiteFrame(source_x=40.0, source_y=60.0, flow_direction_deg=33.0)
        xm = np.array([0.0, 10.0, -5.0])
        ym = np.array([0.0, -3.0, 7.0])
        xs, ys = frame.to_site(xm, ym)
        back_x, back_y = frame.to_model(xs, ys)
        np.testing.assert_allclose(back_x, xm, atol=1e-12)
        np.testing.assert_allclose(back_y, ym, atol=1e-12)

    def test_flow_towards_plus_y(self):
        frame = SiteFrame(source_x=100.0, source_y=20.0, flow_direction_deg=90.0)
        params = make_params()
        site_value = concentration_at_site_points(100.0, 70.0, 900.0, params, frame)
        self.assertAlmostEqual(float(site_value), float(concentration(50.0, 0.0, 0.0, 900.0, params)), places=12)

    def test_grid_matches_point_evaluation(self):
        frame = SiteFrame(source_x=10.0, source_y=30.0, flow_direction_deg=20.0)
        params = make_params(decay_rate=0.001)
        x = np.linspace(0.0, 100.0, 21)
        y = np.linspace(0.0, 80.0, 17)
        grid = concentration_grid(params, frame, 1200.0, x, y)
        self.assertEqual(grid.values.shape, (17, 21))
        expected = concentration_at_site_points(x[13], y[9], 1200.0, params, frame)
        self.assertAlmostEqual(float(grid.values[9, 13]), float(expected), places=12)
        along = math.cos(math.radians(20.0)) * 40.0 + 10.0, math.sin(math.radians(20.0)) * 40.0 + 30.0
        self.assertGreater(float(concentration_at_site_points(*along, 1200.0, params, frame)), 0.0)


if __name__ == "__main__":
    unittest.main()
