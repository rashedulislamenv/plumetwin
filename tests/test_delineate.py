"""Tests for plumetwin.delineate."""

import json
import math
import os
import tempfile
import unittest

import numpy as np

from plumetwin.delineate import delineate, extract_polygons, to_geojson, write_geojson
from plumetwin.sitedata import Grid, read_grid_csv

SIGMA = 20.0
PEAK = 10.0
CENTRE = (100.0, 80.0)


def gaussian_grid() -> Grid:
    x = np.linspace(0.0, 200.0, 401)
    y = np.linspace(0.0, 160.0, 321)
    xx, yy = np.meshgrid(x, y)
    r2 = (xx - CENTRE[0]) ** 2 + (yy - CENTRE[1]) ** 2
    return Grid(x, y, PEAK * np.exp(-r2 / (2.0 * SIGMA**2)))


def ring_signed_area(ring) -> float:
    ring = np.asarray(ring)
    return 0.5 * float(np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]))


class DelineateTests(unittest.TestCase):
    def setUp(self):
        self.grid = gaussian_grid()
        self.threshold = 1.0
        self.radius = SIGMA * math.sqrt(2.0 * math.log(PEAK / self.threshold))

    def test_area_length_and_centroid_of_circular_plume(self):
        plume = delineate(self.grid, self.threshold, flow_direction_deg=37.0)
        self.assertEqual(plume.n_parts, 1)
        self.assertFalse(plume.touches_grid_edge)
        self.assertAlmostEqual(plume.area_m2 / (math.pi * self.radius**2), 1.0, delta=0.002)
        self.assertAlmostEqual(plume.length_m / (2.0 * self.radius), 1.0, delta=0.002)
        self.assertAlmostEqual(plume.centroid[0], CENTRE[0], delta=0.01)
        self.assertAlmostEqual(plume.centroid[1], CENTRE[1], delta=0.01)
        self.assertAlmostEqual(plume.max_concentration, PEAK, places=9)

    def test_dissolved_mass_matches_analytical_integral(self):
        porosity, thickness = 0.3, 4.0
        plume = delineate(self.grid, self.threshold, porosity=porosity, thickness=thickness)
        integral = PEAK * 2.0 * math.pi * SIGMA**2 * (1.0 - self.threshold / PEAK)  # g/m
        expected_kg = porosity * thickness * integral / 1000.0
        self.assertAlmostEqual(plume.dissolved_mass_kg / expected_kg, 1.0, delta=0.005)

    def test_mass_requires_porosity_and_thickness_together(self):
        self.assertIsNone(delineate(self.grid, self.threshold).dissolved_mass_kg)
        with self.assertRaises(ValueError):
            delineate(self.grid, self.threshold, porosity=0.3)
        with self.assertRaises(ValueError):
            delineate(self.grid, self.threshold, porosity=1.5, thickness=2.0)
        with self.assertRaises(ValueError):
            delineate(self.grid, self.threshold, porosity=0.3, thickness=0.0)

    def test_length_follows_flow_direction(self):
        x = np.linspace(-100.0, 100.0, 201)
        y = np.linspace(-100.0, 100.0, 201)
        xx, yy = np.meshgrid(x, y)
        theta = math.radians(30.0)
        along = xx * math.cos(theta) + yy * math.sin(theta)
        across = -xx * math.sin(theta) + yy * math.cos(theta)
        grid = Grid(x, y, 1.0 - (along / 80.0) ** 2 - (across / 20.0) ** 2)
        self.assertAlmostEqual(delineate(grid, 0.0, flow_direction_deg=30.0).length_m, 160.0, delta=0.5)
        self.assertAlmostEqual(delineate(grid, 0.0, flow_direction_deg=120.0).length_m, 40.0, delta=0.5)

    def test_empty_plume(self):
        plume = delineate(self.grid, 50.0, porosity=0.3, thickness=2.0)
        self.assertEqual(plume.n_parts, 0)
        self.assertEqual(plume.area_m2, 0.0)
        self.assertEqual(plume.length_m, 0.0)
        self.assertIsNone(plume.centroid)
        self.assertEqual(plume.dissolved_mass_kg, 0.0)
        collection = to_geojson(plume)
        self.assertEqual(collection["features"], [])

    def test_plume_touching_grid_edge_is_flagged_and_closed(self):
        x = np.linspace(0.0, 100.0, 51)
        y = np.linspace(0.0, 50.0, 26)
        xx, _ = np.meshgrid(x, y)
        plume = delineate(Grid(x, y, xx), 60.0)
        self.assertTrue(plume.touches_grid_edge)
        self.assertAlmostEqual(plume.area_m2, 40.0 * 50.0, places=6)
        ring = plume.polygons[0][0]
        np.testing.assert_array_equal(ring[0], ring[-1])

    def test_two_separate_parts_and_multipolygon(self):
        x = np.linspace(0.0, 200.0, 201)
        y = np.linspace(0.0, 100.0, 101)
        xx, yy = np.meshgrid(x, y)
        values = np.exp(-((xx - 50) ** 2 + (yy - 50) ** 2) / 200.0) + np.exp(
            -((xx - 150) ** 2 + (yy - 50) ** 2) / 200.0
        )
        plume = delineate(Grid(x, y, values), 0.5)
        self.assertEqual(plume.n_parts, 2)
        radius = math.sqrt(200.0 * math.log(2.0))
        self.assertAlmostEqual(plume.length_m, 2.0 * radius, delta=0.2)
        feature = to_geojson(plume)["features"][0]
        self.assertEqual(feature["geometry"]["type"], "MultiPolygon")
        self.assertEqual(len(feature["geometry"]["coordinates"]), 2)

    def test_hole_orientation(self):
        x = np.linspace(-50.0, 50.0, 201)
        xx, yy = np.meshgrid(x, x)
        r = np.hypot(xx, yy)
        donut = np.exp(-((r - 25.0) ** 2) / 50.0)
        plume = delineate(Grid(x, x, donut), 0.5)
        self.assertEqual(plume.n_parts, 1)
        rings = plume.polygons[0]
        self.assertEqual(len(rings), 2)
        self.assertGreater(ring_signed_area(rings[0]), 0.0)
        self.assertLess(ring_signed_area(rings[1]), 0.0)
        half_width = math.sqrt(50.0 * math.log(2.0))
        expected = math.pi * ((25.0 + half_width) ** 2 - (25.0 - half_width) ** 2)
        self.assertAlmostEqual(plume.area_m2 / expected, 1.0, delta=0.005)

    def test_nan_nodes_are_not_assessed(self):
        values = self.grid.values.copy()
        values[:, self.grid.x > CENTRE[0]] = np.nan
        plume = delineate(Grid(self.grid.x, self.grid.y, values), self.threshold)
        self.assertTrue(plume.touches_grid_edge)
        self.assertAlmostEqual(plume.area_m2 / (0.5 * math.pi * self.radius**2), 1.0, delta=0.01)
        with self.assertRaises(ValueError):
            delineate(Grid(self.grid.x, self.grid.y, np.full_like(values, np.nan)), 1.0)

    def test_geojson_structure(self):
        plume = delineate(self.grid, self.threshold, porosity=0.25, thickness=2.0)
        collection = to_geojson(plume, {"compound": "benzene"})
        self.assertEqual(collection["type"], "FeatureCollection")
        self.assertIn("metres", collection["coordinate_system"])
        feature = collection["features"][0]
        self.assertEqual(feature["type"], "Feature")
        self.assertEqual(feature["geometry"]["type"], "Polygon")
        self.assertEqual(feature["properties"]["compound"], "benzene")
        self.assertAlmostEqual(feature["properties"]["area_m2"], plume.area_m2)
        exterior = feature["geometry"]["coordinates"][0]
        self.assertGreaterEqual(len(exterior), 4)
        self.assertEqual(exterior[0], exterior[-1])
        self.assertGreater(ring_signed_area(exterior), 0.0)

    def test_geojson_file_round_trip(self):
        plume = delineate(self.grid, self.threshold)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "plume.geojson")
            write_geojson(path, to_geojson(plume))
            with open(path, encoding="utf-8") as handle:
                loaded = json.load(handle)
        self.assertEqual(loaded, to_geojson(plume))

    def test_extract_polygons_validation(self):
        with self.assertRaises(ValueError):
            extract_polygons(self.grid, float("nan"))


class GridTests(unittest.TestCase):
    def test_csv_round_trip_with_missing_values(self):
        x = np.linspace(0.0, 10.0, 6)
        y = np.linspace(5.0, 9.0, 3)
        values = np.arange(18, dtype=float).reshape(3, 6) / 7.0
        values[1, 2] = np.nan
        grid = Grid(x, y, values)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "grid.csv")
            grid.to_csv(path)
            loaded = read_grid_csv(path)
        np.testing.assert_array_equal(loaded.x, x)
        np.testing.assert_array_equal(loaded.y, y)
        np.testing.assert_array_equal(loaded.values, values)

    def test_invalid_grids_rejected(self):
        with self.assertRaises(ValueError):
            Grid(np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0]), np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            Grid(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            Grid(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.full((2, 2), np.inf))


if __name__ == "__main__":
    unittest.main()
