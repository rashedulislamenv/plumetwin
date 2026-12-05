"""Tests for plumetwin.interpolate (IDW and ordinary kriging)."""

import unittest

import numpy as np
import pandas as pd

from plumetwin.interpolate import (
    Variogram,
    empirical_variogram,
    fit_variogram,
    idw,
    interpolate_wells,
    kriging_weights,
    leave_one_out,
    ordinary_kriging,
)


def synthetic_wells(n: int = 25, seed: int = 7) -> pd.DataFrame:
    """Smooth positive synthetic field sampled at random locations."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 100.0, n)
    y = rng.uniform(0.0, 60.0, n)
    concentration = 0.01 + 5.0 * np.exp(-((x - 40.0) ** 2) / 800.0 - ((y - 30.0) ** 2) / 300.0)
    return pd.DataFrame(
        {"well_id": [f"W{i}" for i in range(n)], "x": x, "y": y, "concentration": concentration}
    )


class IdwTests(unittest.TestCase):
    def test_exact_at_data_points(self):
        wells = synthetic_wells()
        xy = wells[["x", "y"]].to_numpy()
        values = wells["concentration"].to_numpy()
        np.testing.assert_allclose(idw(xy, values, xy), values, rtol=0, atol=1e-12)

    def test_prediction_within_data_range(self):
        wells = synthetic_wells()
        xy = wells[["x", "y"]].to_numpy()
        values = wells["concentration"].to_numpy()
        targets = np.random.default_rng(1).uniform(0, 100, size=(200, 2))
        predicted = idw(xy, values, targets, power=3.0)
        self.assertTrue(np.all(predicted >= values.min() - 1e-12))
        self.assertTrue(np.all(predicted <= values.max() + 1e-12))

    def test_two_point_weights(self):
        xy = np.array([[0.0, 0.0], [3.0, 0.0]])
        predicted = idw(xy, np.array([1.0, 4.0]), np.array([[1.0, 0.0]]), power=2.0)
        self.assertAlmostEqual(float(predicted[0]), (1.0 / 1.0 + 4.0 / 4.0) / (1.0 + 0.25))

    def test_invalid_power(self):
        with self.assertRaises(ValueError):
            idw(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([1.0, 2.0]), np.array([[0.5, 0.5]]), power=0.0)


class VariogramTests(unittest.TestCase):
    def test_model_values(self):
        spherical = Variogram("spherical", nugget=0.2, psill=1.0, range=50.0)
        self.assertEqual(float(spherical(0.0)), 0.0)
        self.assertAlmostEqual(float(spherical(50.0)), 1.2)
        self.assertAlmostEqual(float(spherical(500.0)), 1.2)
        self.assertAlmostEqual(float(spherical(25.0)), 0.2 + 1.5 * 0.5 - 0.5 * 0.125)
        exponential = Variogram("exponential", nugget=0.0, psill=2.0, range=30.0)
        self.assertAlmostEqual(float(exponential(30.0)), 2.0 * (1.0 - np.exp(-3.0)))

    def test_empirical_variogram_counts_all_pairs(self):
        wells = synthetic_wells(n=12)
        xy = wells[["x", "y"]].to_numpy()
        values = wells["concentration"].to_numpy()
        largest = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)).max()
        lags, gamma, counts = empirical_variogram(xy, values, n_lags=6, max_dist=largest)
        self.assertEqual(int(counts.sum()), 12 * 11 // 2)
        self.assertTrue(np.all(gamma >= 0))
        self.assertTrue(np.all(np.diff(lags) > 0))

    def test_fit_returns_valid_model(self):
        wells = synthetic_wells()
        xy = wells[["x", "y"]].to_numpy()
        values = np.log(wells["concentration"].to_numpy())
        for model in ("spherical", "exponential"):
            fitted = fit_variogram(xy, values, model=model)
            self.assertEqual(fitted.model, model)
            self.assertGreaterEqual(fitted.nugget, 0.0)
            self.assertGreater(fitted.psill, 0.0)
            self.assertGreater(fitted.range, 0.0)

    def test_fit_recovers_range_of_simulated_field(self):
        rng = np.random.default_rng(3)
        xy = rng.uniform(0.0, 200.0, size=(150, 2))
        truth = Variogram("exponential", nugget=0.0, psill=2.0, range=60.0)
        distance = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        covariance = truth.psill - truth(distance)
        values = np.linalg.cholesky(covariance + 1e-10 * np.eye(150)) @ rng.standard_normal(150)
        fitted = fit_variogram(xy, values, model="exponential", n_lags=12)
        self.assertGreater(fitted.range, 20.0)
        self.assertLess(fitted.range, 180.0)

    def test_constant_data_rejected(self):
        wells = synthetic_wells()
        xy = wells[["x", "y"]].to_numpy()
        with self.assertRaises(ValueError):
            fit_variogram(xy, np.full(len(wells), 3.0))

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            Variogram("gaussian", 0.0, 1.0, 10.0)


class KrigingTests(unittest.TestCase):
    def setUp(self):
        self.wells = synthetic_wells()
        self.xy = self.wells[["x", "y"]].to_numpy()
        self.values = self.wells["concentration"].to_numpy()

    def test_weights_sum_to_one(self):
        targets = np.random.default_rng(5).uniform(-20, 120, size=(50, 2))
        for variogram in (
            Variogram("spherical", 0.1, 1.0, 40.0),
            Variogram("exponential", 0.0, 2.5, 70.0),
        ):
            weights, _, variance = kriging_weights(self.xy, targets, variogram)
            np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-9)
            self.assertTrue(np.all(variance >= 0))

    def test_exact_at_data_points(self):
        for variogram in (
            Variogram("spherical", 0.3, 1.0, 40.0),
            Variogram("exponential", 0.0, 2.5, 70.0),
        ):
            predicted, variance = ordinary_kriging(self.xy, self.values, self.xy, variogram)
            np.testing.assert_allclose(predicted, self.values, rtol=0, atol=1e-8)
            np.testing.assert_allclose(variance, 0.0, atol=1e-8)

    def test_constant_field_is_reproduced(self):
        variogram = Variogram("spherical", 0.0, 1.0, 40.0)
        targets = np.array([[10.0, 10.0], [55.0, 31.0], [150.0, -20.0]])
        predicted, _ = ordinary_kriging(self.xy, np.full(len(self.xy), 4.2), targets, variogram)
        np.testing.assert_allclose(predicted, 4.2, rtol=1e-9)

    def test_duplicate_locations_rejected(self):
        xy = np.vstack([self.xy, self.xy[:1]])
        with self.assertRaises(ValueError):
            kriging_weights(xy, np.array([[1.0, 1.0]]), Variogram("spherical", 0.0, 1.0, 40.0))


class GridInterpolationTests(unittest.TestCase):
    def setUp(self):
        self.wells = synthetic_wells()
        self.x = np.linspace(0.0, 100.0, 21)
        self.y = np.linspace(0.0, 60.0, 13)

    def test_grid_shapes_and_methods(self):
        for method in ("idw", "ok"):
            result = interpolate_wells(self.wells, self.x, self.y, method=method)
            self.assertEqual(result.grid.values.shape, (13, 21))
            self.assertTrue(np.all(np.isfinite(result.grid.values)))
            self.assertEqual(result.variance is None, method == "idw")
            self.assertEqual(result.variogram is None, method == "idw")

    def test_log_transform_is_exact_and_positive(self):
        wells = self.wells.copy()
        wells.loc[0, ["x", "y"]] = [50.0, 30.0]
        result = interpolate_wells(wells, self.x, self.y, method="ok", log_transform=True)
        self.assertTrue(np.all(result.grid.values > 0))
        self.assertAlmostEqual(
            float(result.grid.values[6, 10]), float(wells.loc[0, "concentration"]), places=8
        )

    def test_log_transform_rejects_zero(self):
        wells = self.wells.copy()
        wells.loc[3, "concentration"] = 0.0
        with self.assertRaises(ValueError):
            interpolate_wells(wells, self.x, self.y, method="ok", log_transform=True)

    def test_clip_to_hull_blanks_outside_nodes(self):
        x = np.linspace(-50.0, 150.0, 21)
        result = interpolate_wells(self.wells, x, self.y, method="ok", clip_to_hull=True)
        self.assertTrue(np.isnan(result.grid.values[:, 0]).all())
        self.assertTrue(np.isfinite(result.grid.values).any())
        np.testing.assert_array_equal(np.isnan(result.grid.values), np.isnan(result.variance.values))

    def test_leave_one_out_report(self):
        for method, log in (("idw", False), ("ok", False), ("ok", True)):
            table, stats = leave_one_out(self.wells, method=method, log_transform=log)
            self.assertEqual(len(table), len(self.wells))
            self.assertEqual(stats["n"], len(self.wells))
            error = table["predicted"].to_numpy() - table["observed"].to_numpy()
            self.assertAlmostEqual(stats["rmse"], float(np.sqrt(np.mean(error**2))))
            self.assertAlmostEqual(stats["me"], float(np.mean(error)))
            self.assertGreater(stats["rmse"], 0.0)

    def test_missing_column_rejected(self):
        with self.assertRaises(ValueError):
            interpolate_wells(self.wells.drop(columns=["concentration"]), self.x, self.y)

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            interpolate_wells(self.wells, self.x, self.y, method="spline")


if __name__ == "__main__":
    unittest.main()
