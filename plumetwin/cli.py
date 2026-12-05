"""Command-line interface: ``python -m plumetwin.cli <tool> ...``.

Subcommands
-----------
``init``         write a new twin state JSON from parameter values
``transport``    evaluate the Domenico model on a grid or at listed points
``interpolate``  grid monitoring-well concentrations (IDW or ordinary kriging)
``delineate``    delineate the plume above a threshold, export GeoJSON
``assimilate``   calibrate the twin state to monitoring rounds and/or forecast

Every subcommand prints a JSON summary to standard output.  Coordinates are
local site coordinates in metres, times are days, concentrations mg/L.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import __version__
from .assimilate import (
    DEFAULT_FLOOR,
    FITTABLE,
    MonitoringRound,
    TwinState,
    assimilate,
    forecast,
    load_state,
)
from .delineate import delineate, feature_collection, plume_feature, to_geojson, write_geojson
from .interpolate import METHODS, VARIOGRAM_MODELS, interpolate_wells, leave_one_out
from .sitedata import read_grid_csv, read_wells_csv, regular_axes
from .transport import (
    SiteFrame,
    TransportParameters,
    concentration_at_site_points,
    concentration_grid,
)

GRID_OPTIONS = ("xmin", "xmax", "ymin", "ymax", "nx", "ny")


def _add_grid_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("grid (local site coordinates, metres)")
    for name in ("xmin", "xmax", "ymin", "ymax"):
        group.add_argument(f"--{name}", type=float, help=f"grid limit {name} [m]")
    group.add_argument("--nx", type=int, help="number of grid nodes along x")
    group.add_argument("--ny", type=int, help="number of grid nodes along y")


def _grid_axes(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    missing = [f"--{name}" for name in GRID_OPTIONS if getattr(args, name) is None]
    if missing:
        raise ValueError(f"grid definition incomplete, missing {', '.join(missing)}")
    return regular_axes(args.xmin, args.xmax, args.ymin, args.ymax, args.nx, args.ny)


def _write_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _emit(summary: dict[str, Any]) -> None:
    print(json.dumps(summary, indent=2, allow_nan=False))


def _cmd_init(args: argparse.Namespace) -> dict[str, Any]:
    state = TwinState(
        site_name=args.site_name,
        frame=SiteFrame(args.source_x, args.source_y, args.flow_direction_deg),
        params=TransportParameters(
            source_concentration=args.source_concentration,
            velocity=args.velocity,
            alpha_x=args.alpha_x,
            alpha_y=args.alpha_y,
            alpha_z=args.alpha_z,
            source_width=args.source_width,
            source_thickness=args.source_thickness,
            retardation=args.retardation,
            decay_rate=args.decay_rate,
        ),
    )
    state.save(args.out)
    return {"tool": "init", "state": args.out, **state.to_dict()}


def _cmd_transport(args: argparse.Namespace) -> dict[str, Any]:
    state = load_state(args.state)
    if args.time <= 0:
        raise ValueError("--time must be a positive number of days")
    summary: dict[str, Any] = {"tool": "transport", "time_days": args.time, "z_m": args.z, "out": args.out}
    if args.points is not None:
        points = pd.read_csv(args.points)
        missing = [c for c in ("x", "y") if c not in points.columns]
        if missing:
            raise ValueError(f"{args.points}: missing column(s) {missing}")
        depth = points["z"].to_numpy(dtype=float) if "z" in points.columns else args.z
        points["model_concentration"] = concentration_at_site_points(
            points["x"].to_numpy(dtype=float),
            points["y"].to_numpy(dtype=float),
            args.time,
            state.params,
            state.frame,
            z=depth,
        )
        points.to_csv(args.out, index=False)
        values = points["model_concentration"].to_numpy()
        summary["n_points"] = int(values.size)
    else:
        x, y = _grid_axes(args)
        grid = concentration_grid(state.params, state.frame, args.time, x, y, z=args.z)
        grid.to_csv(args.out)
        values = grid.values
        summary["nx"], summary["ny"] = int(x.size), int(y.size)
    summary["max_concentration_mg_per_L"] = float(values.max())
    summary["min_concentration_mg_per_L"] = float(values.min())
    return summary


def _cmd_interpolate(args: argparse.Namespace) -> dict[str, Any]:
    wells = read_wells_csv(args.wells)
    x, y = _grid_axes(args)
    options = dict(
        method=args.method,
        power=args.power,
        variogram_model=args.variogram,
        log_transform=args.log,
        n_lags=args.n_lags,
        max_dist=args.max_dist,
    )
    result = interpolate_wells(wells, x, y, clip_to_hull=args.clip_hull, **options)
    result.grid.to_csv(args.out)
    table, stats = leave_one_out(wells, **options)
    summary: dict[str, Any] = {
        "tool": "interpolate",
        "method": args.method,
        "log_transform": args.log,
        "n_wells": int(len(wells)),
        "out": args.out,
        "clip_to_hull": args.clip_hull,
        "n_nodes_with_value": int(np.isfinite(result.grid.values).sum()),
        "grid_min_mg_per_L": float(np.nanmin(result.grid.values)),
        "grid_max_mg_per_L": float(np.nanmax(result.grid.values)),
        "variogram": None if result.variogram is None else result.variogram.to_dict(),
        "leave_one_out": {"n": stats["n"], "rmse_mg_per_L": stats["rmse"], "me_mg_per_L": stats["me"]},
    }
    if args.variance_out is not None:
        if result.variance is None:
            raise ValueError("--variance-out is only available with --method ok")
        result.variance.to_csv(args.variance_out, value_column="kriging_variance")
        summary["variance_out"] = args.variance_out
    if args.cv_out is not None:
        table.to_csv(args.cv_out, index=False)
        summary["cv_out"] = args.cv_out
    if args.report is not None:
        _write_json(args.report, summary)
    return summary


def _cmd_delineate(args: argparse.Namespace) -> dict[str, Any]:
    if args.state is not None and args.flow_direction_deg is not None:
        raise ValueError("give either --state or --flow-direction-deg, not both")
    direction = 0.0 if args.flow_direction_deg is None else args.flow_direction_deg
    if args.state is not None:
        direction = load_state(args.state).frame.flow_direction_deg
    grid = read_grid_csv(args.grid, value_column=args.value_column)
    plume = delineate(
        grid,
        args.threshold,
        flow_direction_deg=direction,
        porosity=args.porosity,
        thickness=args.thickness,
    )
    summary: dict[str, Any] = {"tool": "delineate", "grid": args.grid, **plume.summary()}
    if args.geojson is not None:
        write_geojson(args.geojson, to_geojson(plume))
        summary["geojson"] = args.geojson
    if args.summary is not None:
        _write_json(args.summary, summary)
    return summary


def _parse_bounds(items: Sequence[str] | None) -> dict[str, tuple[float, float]] | None:
    if not items:
        return None
    bounds = {}
    for item in items:
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"--bounds expects NAME:LOWER:UPPER, got {item!r}")
        try:
            bounds[parts[0]] = (float(parts[1]), float(parts[2]))
        except ValueError as exc:
            raise ValueError(f"--bounds expects numeric limits, got {item!r}") from exc
    return bounds


def _cmd_assimilate(args: argparse.Namespace) -> dict[str, Any]:
    state = load_state(args.state)
    summary: dict[str, Any] = {"tool": "assimilate", "state_in": args.state}
    if args.wells is None and args.forecast_times is None:
        raise ValueError("nothing to do: give --wells/--time to update and/or --forecast-times")
    if args.wells is not None:
        if args.time is None or len(args.time) != len(args.wells):
            raise ValueError("--time needs one value (days) for every file given to --wells")
        if args.out_state is None:
            raise ValueError("--out-state is required when --wells is given")
        rounds = [
            MonitoringRound(read_wells_csv(path), time, label=path)
            for path, time in zip(args.wells, args.time)
        ]
        state, result = assimilate(
            state,
            rounds,
            fit=args.fit,
            bounds=_parse_bounds(args.bounds),
            floor=args.floor,
            confidence=args.confidence,
            label=args.label,
        )
        state.save(args.out_state)
        summary.update({"state_out": args.out_state, **result.to_dict()})
        summary["n_history_records"] = len(state.history)
    if args.forecast_times is not None:
        if args.threshold is None:
            raise ValueError("--threshold is required with --forecast-times")
        x, y = _grid_axes(args)
        steps = forecast(
            state,
            args.forecast_times,
            args.threshold,
            x,
            y,
            z=args.z,
            porosity=args.porosity,
            thickness=args.thickness,
        )
        rows = [{"time_days": time, **plume.summary()} for time, plume in steps]
        summary["forecast"] = rows
        if args.forecast_out is not None:
            pd.DataFrame(rows).to_csv(args.forecast_out, index=False)
            summary["forecast_out"] = args.forecast_out
        if args.forecast_geojson is not None:
            features = [plume_feature(plume, {"time_days": time}) for time, plume in steps]
            write_geojson(args.forecast_geojson, feature_collection(features))
            summary["forecast_geojson"] = args.forecast_geojson
    if args.report is not None:
        _write_json(args.report, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for all subcommands."""
    parser = argparse.ArgumentParser(
        prog="plumetwin",
        description=(
            "Screening-level digital-twin toolkit for dissolved hydrocarbon plumes. "
            "Coordinates: local site metres; time: days; concentration: mg/L."
        ),
    )
    parser.add_argument("--version", action="version", version=f"plumetwin {__version__}")
    sub = parser.add_subparsers(dest="tool", required=True)

    p = sub.add_parser("init", help="create a twin state JSON file")
    p.add_argument("--out", required=True, help="output twin state JSON")
    p.add_argument("--site-name", default="", help="free-text site label")
    p.add_argument("--source-x", type=float, required=True, help="source centre x [m]")
    p.add_argument("--source-y", type=float, required=True, help="source centre y [m]")
    p.add_argument("--flow-direction-deg", type=float, required=True,
                   help="flow direction, degrees counter-clockwise from +x")
    p.add_argument("--source-concentration", type=float, required=True, help="C0 [mg/L]")
    p.add_argument("--velocity", type=float, required=True, help="seepage velocity [m/day]")
    p.add_argument("--alpha-x", type=float, required=True, help="longitudinal dispersivity [m]")
    p.add_argument("--alpha-y", type=float, required=True, help="transverse dispersivity [m]")
    p.add_argument("--alpha-z", type=float, required=True, help="vertical dispersivity [m]")
    p.add_argument("--source-width", type=float, required=True, help="source width [m]")
    p.add_argument("--source-thickness", type=float, required=True, help="source thickness [m]")
    p.add_argument("--retardation", type=float, default=1.0, help="retardation factor [-]")
    p.add_argument("--decay-rate", type=float, default=0.0, help="first-order decay rate [1/day]")
    p.set_defaults(handler=_cmd_init)

    p = sub.add_parser("transport", help="evaluate the Domenico transport model")
    p.add_argument("--state", required=True, help="twin state JSON")
    p.add_argument("--time", type=float, required=True, help="time since source activation [days]")
    p.add_argument("--z", type=float, default=0.0, help="vertical offset from source centre [m]")
    p.add_argument("--points", help="CSV with columns x, y (optional z): evaluate there instead of a grid")
    p.add_argument("--out", required=True, help="output CSV")
    _add_grid_options(p)
    p.set_defaults(handler=_cmd_transport)

    p = sub.add_parser("interpolate", help="interpolate well concentrations onto a grid")
    p.add_argument("--wells", required=True, help="CSV with columns well_id, x, y, concentration")
    p.add_argument("--method", choices=METHODS, default="ok", help="ok = ordinary kriging")
    p.add_argument("--power", type=float, default=2.0, help="IDW distance exponent")
    p.add_argument("--variogram", choices=VARIOGRAM_MODELS, default="spherical")
    p.add_argument("--log", action="store_true", help="interpolate ln(concentration)")
    p.add_argument("--n-lags", type=int, default=10, help="number of variogram lag bins")
    p.add_argument("--max-dist", type=float, help="largest variogram lag [m]")
    p.add_argument("--clip-hull", action="store_true",
                   help="leave nodes outside the convex hull of the wells empty (no extrapolation)")
    p.add_argument("--out", required=True, help="output grid CSV (x, y, concentration)")
    p.add_argument("--variance-out", help="output kriging-variance grid CSV")
    p.add_argument("--cv-out", help="output leave-one-out table CSV")
    p.add_argument("--report", help="output JSON report")
    _add_grid_options(p)
    p.set_defaults(handler=_cmd_interpolate)

    p = sub.add_parser("delineate", help="delineate the plume above a threshold")
    p.add_argument("--grid", required=True, help="grid CSV (x, y, value)")
    p.add_argument("--value-column", default="concentration", help="name of the value column")
    p.add_argument("--threshold", type=float, required=True,
                   help="user-supplied concentration threshold [mg/L]")
    p.add_argument("--flow-direction-deg", type=float,
                   help="flow direction, degrees counter-clockwise from +x (default 0)")
    p.add_argument("--state", help="twin state JSON to take the flow direction from")
    p.add_argument("--porosity", type=float, help="effective porosity [-]")
    p.add_argument("--thickness", type=float, help="saturated plume thickness [m]")
    p.add_argument("--geojson", help="output GeoJSON with the plume boundary")
    p.add_argument("--summary", help="output JSON summary")
    p.set_defaults(handler=_cmd_delineate)

    p = sub.add_parser("assimilate", help="update the twin state with monitoring data and/or forecast")
    p.add_argument("--state", required=True, help="current twin state JSON")
    p.add_argument("--wells", nargs="+", help="one or more monitoring-round CSV files (fitted jointly)")
    p.add_argument("--time", type=float, nargs="+", help="sampling time [days] of each --wells file")
    p.add_argument("--fit", nargs="+", choices=FITTABLE, default=list(FITTABLE),
                   help="parameters to calibrate")
    p.add_argument("--bounds", nargs="+", metavar="NAME:LOWER:UPPER", help="parameter bounds")
    p.add_argument("--floor", type=float, default=DEFAULT_FLOOR,
                   help="floor concentration used inside logarithms [mg/L]")
    p.add_argument("--confidence", type=float, default=0.95, help="confidence level")
    p.add_argument("--label", help="label stored in the update history")
    p.add_argument("--out-state", help="output (updated) twin state JSON")
    p.add_argument("--forecast-times", type=float, nargs="+", help="forecast times [days]")
    p.add_argument("--threshold", type=float, help="plume threshold for the forecast [mg/L]")
    p.add_argument("--z", type=float, default=0.0, help="vertical offset of the forecast slice [m]")
    p.add_argument("--porosity", type=float, help="effective porosity [-]")
    p.add_argument("--thickness", type=float, help="saturated plume thickness [m]")
    p.add_argument("--forecast-out", help="output forecast table CSV")
    p.add_argument("--forecast-geojson", help="output GeoJSON with one plume boundary per time")
    p.add_argument("--report", help="output JSON report")
    _add_grid_options(p)
    p.set_defaults(handler=_cmd_assimilate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        _emit(args.handler(args))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _tool_main(tool: str) -> int:
    return main([tool, *sys.argv[1:]])


def main_transport() -> int:
    """Entry point for the ``plumetwin-transport`` console script."""
    return _tool_main("transport")


def main_interpolate() -> int:
    """Entry point for the ``plumetwin-interpolate`` console script."""
    return _tool_main("interpolate")


def main_delineate() -> int:
    """Entry point for the ``plumetwin-delineate`` console script."""
    return _tool_main("delineate")


def main_assimilate() -> int:
    """Entry point for the ``plumetwin-assimilate`` console script."""
    return _tool_main("assimilate")


if __name__ == "__main__":
    sys.exit(main())
