"""End-to-end demonstration of every plumetwin tool on the SYNTHETIC sample data.

Steps
-----
1. assimilate  - update the (deliberately wrong) initial twin state with the
                 three synthetic monitoring rounds, one update per round,
                 each update fitted to all rounds available so far.
2. transport   - evaluate the calibrated model on a grid for round 3.
3. interpolate - grid the round-3 well data (IDW and ordinary kriging of
                 ln concentration) with leave-one-out cross-validation.
4. delineate   - delineate the plume above an illustrative threshold on the
                 model grid and on the kriged grid, and export GeoJSON.
5. forecast    - project the plume extent at later times.

The threshold, porosity and thickness below are illustrative inputs for the
synthetic site, not recommended or regulatory values.

Usage (from the repository root)::

    python examples/run_demo.py [--outdir demo_output]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from plumetwin.assimilate import MonitoringRound, assimilate, forecast, load_state  # noqa: E402
from plumetwin.delineate import (  # noqa: E402
    delineate,
    feature_collection,
    plume_feature,
    to_geojson,
    write_geojson,
)
from plumetwin.interpolate import interpolate_wells, leave_one_out  # noqa: E402
from plumetwin.sitedata import read_wells_csv, regular_axes  # noqa: E402
from plumetwin.transport import concentration_grid  # noqa: E402

ROUND_TIMES_DAYS = (365.0, 730.0, 1460.0)
FIT_PER_UPDATE = (
    ("source_concentration", "velocity"),
    ("source_concentration", "velocity", "decay_rate"),
    ("source_concentration", "velocity", "decay_rate"),
)
THRESHOLD = 0.005  # mg/L, illustrative user-supplied threshold
POROSITY = 0.30  # illustrative
THICKNESS = 3.0  # m, illustrative
FORECAST_TIMES_DAYS = (1460.0, 2190.0, 3650.0, 7300.0)
GRID = dict(xmin=0.0, xmax=260.0, ymin=0.0, ymax=200.0, nx=131, ny=101)


def describe(label: str, plume) -> None:
    """Print one line summarising a plume delineation."""
    mass = "n/a" if plume.dissolved_mass_kg is None else f"{plume.dissolved_mass_kg:.2f} kg"
    print(
        f"  {label}: area {plume.area_m2:.0f} m2, length {plume.length_m:.1f} m, "
        f"dissolved mass {mass}, parts {plume.n_parts}, truncated {plume.touches_grid_edge}"
    )


def main() -> None:
    """Run the demonstration and write the outputs to ``--outdir``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--outdir", default="demo_output", help="directory for the output files")
    outdir = Path(parser.parse_args().outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rounds = [
        MonitoringRound(read_wells_csv(HERE / f"wells_round{i}.csv"), time, label=f"round {i}")
        for i, time in enumerate(ROUND_TIMES_DAYS, start=1)
    ]
    state = load_state(HERE / "twin_state_initial.json")
    x, y = regular_axes(**GRID)

    print("1. assimilate (synthetic rounds; each update uses all rounds so far)")
    for i, fit in enumerate(FIT_PER_UPDATE, start=1):
        state, result = assimilate(state, rounds[:i], fit=fit, label=f"rounds 1-{i}")
        print(f"  update {i}: rmse_ln {result.rmse_ln_before:.3f} -> {result.rmse_ln_after:.3f}")
        for name, value in result.fitted.items():
            interval = result.ci[name]
            shown = "n/a" if interval is None else f"{interval[0]:.4g} to {interval[1]:.4g}"
            print(f"    {name} = {value:.4g} (95% CI {shown})")
    state.save(outdir / "twin_state_updated.json")

    print("2. transport (calibrated model, t = 1460 d)")
    model_grid = concentration_grid(state.params, state.frame, ROUND_TIMES_DAYS[-1], x, y)
    model_grid.to_csv(outdir / "model_grid_round3.csv")
    print(f"  grid {x.size} x {y.size}, max concentration {model_grid.values.max():.3f} mg/L")

    print("3. interpolate (round 3 wells)")
    wells = rounds[-1].wells
    idw_result = interpolate_wells(wells, x, y, method="idw", clip_to_hull=True)
    idw_result.grid.to_csv(outdir / "idw_grid_round3.csv")
    _, idw_stats = leave_one_out(wells, method="idw")
    print(f"  IDW (power 2): LOO RMSE {idw_stats['rmse']:.3f} mg/L, ME {idw_stats['me']:.3f} mg/L")
    ok_result = interpolate_wells(wells, x, y, method="ok", log_transform=True, clip_to_hull=True)
    ok_result.grid.to_csv(outdir / "kriging_grid_round3.csv")
    table, ok_stats = leave_one_out(wells, method="ok", log_transform=True)
    table.to_csv(outdir / "kriging_loo_round3.csv", index=False)
    variogram = ok_result.variogram
    print(
        f"  OK of ln(C): {variogram.model} variogram, nugget {variogram.nugget:.3g}, "
        f"partial sill {variogram.psill:.3g}, range {variogram.range:.1f} m"
    )
    print(f"  OK of ln(C): LOO RMSE {ok_stats['rmse']:.3f} mg/L, ME {ok_stats['me']:.3f} mg/L")

    print(f"4. delineate (threshold {THRESHOLD} mg/L, illustrative)")
    direction = state.frame.flow_direction_deg
    model_plume = delineate(model_grid, THRESHOLD, direction, POROSITY, THICKNESS)
    kriged_plume = delineate(ok_result.grid, THRESHOLD, direction, POROSITY, THICKNESS)
    describe("model  ", model_plume)
    describe("kriging", kriged_plume)
    write_geojson(outdir / "plume_model_round3.geojson", to_geojson(model_plume, {"source": "model"}))
    write_geojson(outdir / "plume_kriging_round3.geojson", to_geojson(kriged_plume, {"source": "kriging"}))

    print("5. forecast (current twin state)")
    steps = forecast(state, FORECAST_TIMES_DAYS, THRESHOLD, x, y, porosity=POROSITY, thickness=THICKNESS)
    for time, plume in steps:
        describe(f"t = {time:6.0f} d", plume)
    write_geojson(
        outdir / "plume_forecast.geojson",
        feature_collection(plume_feature(plume, {"time_days": time}) for time, plume in steps),
    )
    print(f"outputs written to {outdir.resolve()}")


if __name__ == "__main__":
    main()
