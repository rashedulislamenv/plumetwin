"""Tests for the command-line interface (every subcommand, in a temp folder)."""

import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from plumetwin.assimilate import load_state
from plumetwin.cli import main
from plumetwin.sitedata import read_grid_csv
from plumetwin.transport import SiteFrame, TransportParameters, concentration_at_site_points

GRID_ARGS = ["--xmin", "0", "--xmax", "200", "--ymin", "0", "--ymax", "100", "--nx", "51", "--ny", "26"]
INIT_ARGS = [
    "--site-name", "cli test site",
    "--source-x", "20", "--source-y", "50", "--flow-direction-deg", "0",
    "--source-concentration", "5", "--velocity", "0.06",
    "--alpha-x", "6", "--alpha-y", "0.6", "--alpha-z", "0.05",
    "--source-width", "10", "--source-thickness", "3",
    "--retardation", "1.2", "--decay-rate", "0.0008",
]
TRUTH = TransportParameters(10.0, 0.10, 6.0, 0.6, 0.05, 10.0, 3.0, 1.2, 0.0015)
FRAME = SiteFrame(20.0, 50.0, 0.0)


def run(arguments: list[str]) -> tuple[int, dict | None, str]:
    """Run the CLI, returning (exit code, parsed stdout JSON, stderr text)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(arguments)
    text = out.getvalue()
    return code, (json.loads(text) if text.strip() else None), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.state = self.path("state.json")
        code, _, _ = run(["init", "--out", self.state, *INIT_ARGS])
        self.assertEqual(code, 0)
        rng = np.random.default_rng(2)
        along = np.array([2, 10, 20, 35, 50, 70, 90, 115, 20, 20, 45, 45, 80, 80, 110], dtype=float)
        across = np.array([0, 3, -2, 1, 0, 2, -3, 0, 6, -6, 9, -9, 12, -12, 15], dtype=float)
        self.wells = []
        for number, time in enumerate((500.0, 1500.0), start=1):
            clean = concentration_at_site_points(20.0 + along, 50.0 + across, time, TRUTH, FRAME)
            table = pd.DataFrame(
                {
                    "well_id": [f"MW-{i}" for i in range(along.size)],
                    "x": 20.0 + along,
                    "y": 50.0 + across,
                    "concentration": np.maximum(clean * rng.lognormal(0.0, 0.1, along.size), 1e-3),
                }
            )
            path = self.path(f"round{number}.csv")
            table.to_csv(path, index=False)
            self.wells.append(path)

    def path(self, name: str) -> str:
        return os.path.join(self._folder.name, name)

    def test_init_writes_state(self):
        state = load_state(self.state)
        self.assertEqual(state.site_name, "cli test site")
        self.assertEqual(state.params.velocity, 0.06)
        self.assertEqual(state.history, [])

    def test_transport_grid_and_points(self):
        grid_path = self.path("model.csv")
        code, summary, _ = run(["transport", "--state", self.state, "--time", "1500", "--out", grid_path, *GRID_ARGS])
        self.assertEqual(code, 0)
        self.assertEqual((summary["nx"], summary["ny"]), (51, 26))
        grid = read_grid_csv(grid_path)
        self.assertEqual(grid.values.shape, (26, 51))
        self.assertAlmostEqual(summary["max_concentration_mg_per_L"], float(grid.values.max()))

        points_path = self.path("points.csv")
        code, summary, _ = run(
            ["transport", "--state", self.state, "--time", "1500", "--points", self.wells[0], "--out", points_path]
        )
        self.assertEqual(code, 0)
        points = pd.read_csv(points_path)
        self.assertIn("model_concentration", points.columns)
        self.assertEqual(summary["n_points"], len(points))

    def test_transport_without_grid_reports_error(self):
        code, summary, err = run(["transport", "--state", self.state, "--time", "10", "--out", self.path("x.csv")])
        self.assertEqual(code, 2)
        self.assertIsNone(summary)
        self.assertIn("grid definition incomplete", err)

    def test_interpolate_idw_and_kriging(self):
        for extra in (["--method", "idw"], ["--method", "ok", "--log", "--variogram", "exponential", "--clip-hull"]):
            grid_path = self.path("interp.csv")
            cv_path = self.path("cv.csv")
            report_path = self.path("report.json")
            arguments = ["interpolate", "--wells", self.wells[1], "--out", grid_path,
                         "--cv-out", cv_path, "--report", report_path, *extra, *GRID_ARGS]
            if "ok" in extra:
                arguments += ["--variance-out", self.path("variance.csv")]
            code, summary, err = run(arguments)
            self.assertEqual(code, 0, err)
            self.assertEqual(read_grid_csv(grid_path).values.shape, (26, 51))
            self.assertEqual(len(pd.read_csv(cv_path)), 15)
            self.assertGreater(summary["leave_one_out"]["rmse_mg_per_L"], 0.0)
            with open(report_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), summary)
            if "ok" in extra:
                self.assertEqual(summary["variogram"]["model"], "exponential")
                variance = read_grid_csv(self.path("variance.csv"), value_column="kriging_variance")
                self.assertEqual(variance.values.shape, (26, 51))
            else:
                self.assertIsNone(summary["variogram"])

    def test_delineate_writes_geojson(self):
        grid_path = self.path("model.csv")
        run(["transport", "--state", self.state, "--time", "1500", "--out", grid_path, *GRID_ARGS])
        geojson_path = self.path("plume.geojson")
        summary_path = self.path("plume.json")
        code, summary, err = run(
            ["delineate", "--grid", grid_path, "--threshold", "0.05", "--state", self.state,
             "--porosity", "0.3", "--thickness", "3", "--geojson", geojson_path, "--summary", summary_path]
        )
        self.assertEqual(code, 0, err)
        self.assertGreater(summary["area_m2"], 0.0)
        self.assertGreater(summary["dissolved_mass_kg"], 0.0)
        with open(geojson_path, encoding="utf-8") as handle:
            collection = json.load(handle)
        self.assertEqual(collection["type"], "FeatureCollection")
        self.assertEqual(collection["features"][0]["geometry"]["type"], "Polygon")

    def test_assimilate_updates_state_and_forecasts(self):
        out_state = self.path("state_updated.json")
        forecast_csv = self.path("forecast.csv")
        forecast_geojson = self.path("forecast.geojson")
        code, summary, err = run(
            ["assimilate", "--state", self.state, "--wells", *self.wells, "--time", "500", "1500",
             "--label", "joint", "--out-state", out_state,
             "--forecast-times", "2000", "4000", "--threshold", "0.05",
             "--forecast-out", forecast_csv, "--forecast-geojson", forecast_geojson,
             "--report", self.path("assimilate.json"), *GRID_ARGS]
        )
        self.assertEqual(code, 0, err)
        self.assertLess(summary["rmse_ln_after"], summary["rmse_ln_before"])
        updated = load_state(out_state)
        self.assertEqual(len(updated.history), 1)
        self.assertEqual(updated.history[0]["label"], "joint")
        self.assertAlmostEqual(updated.params.velocity / TRUTH.velocity, 1.0, delta=0.25)
        self.assertAlmostEqual(updated.params.source_concentration / TRUTH.source_concentration, 1.0, delta=0.25)
        self.assertEqual(len(pd.read_csv(forecast_csv)), 2)
        with open(forecast_geojson, encoding="utf-8") as handle:
            collection = json.load(handle)
        self.assertEqual([f["properties"]["time_days"] for f in collection["features"]], [2000.0, 4000.0])

    def test_forecast_only(self):
        code, summary, err = run(
            ["assimilate", "--state", self.state, "--forecast-times", "3000", "--threshold", "0.05", *GRID_ARGS]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(len(summary["forecast"]), 1)
        self.assertNotIn("state_out", summary)

    def test_errors_return_exit_code_2(self):
        code, _, err = run(["assimilate", "--state", self.state])
        self.assertEqual(code, 2)
        self.assertIn("nothing to do", err)
        code, _, err = run(["delineate", "--grid", self.path("missing.csv"), "--threshold", "1"])
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("error:"))
        code, _, err = run(
            ["assimilate", "--state", self.state, "--wells", self.wells[0], "--time", "500",
             "--out-state", self.path("s.json"), "--bounds", "velocity:abc:1"]
        )
        self.assertEqual(code, 2)
        self.assertIn("--bounds", err)


if __name__ == "__main__":
    unittest.main()
