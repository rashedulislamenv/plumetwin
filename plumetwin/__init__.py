"""plumetwin: a lightweight digital-twin toolkit for dissolved hydrocarbon plumes.

The package couples an analytical transport model (Domenico, 1987) with
monitoring-well data: interpolation of measured concentrations, plume
delineation above a user-supplied threshold, and calibration of the model to
new monitoring rounds.  It is a simplified screening and research tool.

Units used throughout: local site coordinates in metres, time in days,
concentrations in mg/L.
"""

__version__ = "0.1.0"

from .assimilate import (
    CalibrationResult,
    MonitoringRound,
    TwinState,
    assimilate,
    calibrate,
    forecast,
    load_state,
)
from .delineate import PlumeDelineation, delineate, extract_polygons, to_geojson, write_geojson
from .interpolate import (
    InterpolationResult,
    Variogram,
    empirical_variogram,
    fit_variogram,
    idw,
    interpolate_wells,
    kriging_weights,
    leave_one_out,
    ordinary_kriging,
)
from .sitedata import Grid, read_grid_csv, read_wells_csv, regular_axes
from .transport import (
    SiteFrame,
    TransportParameters,
    concentration,
    concentration_at_site_points,
    concentration_grid,
)

__all__ = [
    "CalibrationResult",
    "Grid",
    "InterpolationResult",
    "MonitoringRound",
    "PlumeDelineation",
    "SiteFrame",
    "TransportParameters",
    "TwinState",
    "Variogram",
    "__version__",
    "assimilate",
    "calibrate",
    "concentration",
    "concentration_at_site_points",
    "concentration_grid",
    "delineate",
    "empirical_variogram",
    "extract_polygons",
    "fit_variogram",
    "forecast",
    "idw",
    "interpolate_wells",
    "kriging_weights",
    "leave_one_out",
    "load_state",
    "ordinary_kriging",
    "read_grid_csv",
    "read_wells_csv",
    "regular_axes",
    "to_geojson",
    "write_geojson",
]
