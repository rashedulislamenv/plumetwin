"""Shared data containers and file readers used by every plumetwin tool.

All coordinates are *local site coordinates in metres* (an arbitrary
Cartesian site grid), not geographic longitude/latitude.  Concentrations are
in mg/L (numerically equal to g/m^3).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

WELL_COLUMNS: tuple[str, ...] = ("well_id", "x", "y", "concentration")


@dataclass(frozen=True)
class Grid:
    """Values on a regular, axis-aligned 2-D grid of nodes.

    Attributes
    ----------
    x : numpy.ndarray
        Node x coordinates [m], shape ``(nx,)``, strictly increasing and
        uniformly spaced.
    y : numpy.ndarray
        Node y coordinates [m], shape ``(ny,)``, strictly increasing and
        uniformly spaced.
    values : numpy.ndarray
        Node values, shape ``(ny, nx)``; ``values[j, i]`` belongs to the node
        ``(x[i], y[j])``.  ``NaN`` marks nodes without an estimate (for
        example outside the convex hull of the wells); infinities are not
        allowed.
    """

    x: np.ndarray
    y: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        x = np.asarray(self.x, dtype=float)
        y = np.asarray(self.y, dtype=float)
        values = np.asarray(self.values, dtype=float)
        for name, axis in (("x", x), ("y", y)):
            if axis.ndim != 1 or axis.size < 2:
                raise ValueError(f"grid axis {name} must be 1-D with at least 2 nodes")
            if not np.all(np.isfinite(axis)):
                raise ValueError(f"grid axis {name} contains non-finite values")
            steps = np.diff(axis)
            if np.any(steps <= 0):
                raise ValueError(f"grid axis {name} must be strictly increasing")
            if not np.allclose(steps, steps[0], rtol=1e-6, atol=0.0):
                raise ValueError(f"grid axis {name} must be uniformly spaced")
        if values.shape != (y.size, x.size):
            raise ValueError(
                f"grid values must have shape (ny, nx) = ({y.size}, {x.size}), "
                f"got {values.shape}"
            )
        if np.any(np.isinf(values)):
            raise ValueError("grid values must not be infinite")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "values", values)

    @property
    def dx(self) -> float:
        """Node spacing along x [m]."""
        return float((self.x[-1] - self.x[0]) / (self.x.size - 1))

    @property
    def dy(self) -> float:
        """Node spacing along y [m]."""
        return float((self.y[-1] - self.y[0]) / (self.y.size - 1))

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2-D coordinate arrays ``(X, Y)``, each of shape ``(ny, nx)``."""
        return np.meshgrid(self.x, self.y)

    def to_frame(self, value_column: str = "concentration") -> pd.DataFrame:
        """Return the grid as a long table with columns ``x, y, <value_column>``."""
        xx, yy = self.mesh()
        return pd.DataFrame(
            {"x": xx.ravel(), "y": yy.ravel(), value_column: self.values.ravel()}
        )

    def to_csv(self, path: str | Path, value_column: str = "concentration") -> None:
        """Write the grid as a long-format CSV (one row per node)."""
        self.to_frame(value_column).to_csv(path, index=False)


def regular_axes(
    xmin: float, xmax: float, ymin: float, ymax: float, nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build the node coordinate axes of a regular grid.

    Parameters
    ----------
    xmin, xmax, ymin, ymax : float
        Grid extent in local site coordinates [m]; the first and last nodes
        lie exactly on these limits.
    nx, ny : int
        Number of nodes along x and y (each at least 2).
    """
    if not all(np.isfinite(v) for v in (xmin, xmax, ymin, ymax)):
        raise ValueError("grid limits must be finite numbers")
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("grid limits must satisfy xmax > xmin and ymax > ymin")
    if int(nx) != nx or int(ny) != ny or nx < 2 or ny < 2:
        raise ValueError("nx and ny must be integers >= 2")
    return np.linspace(xmin, xmax, int(nx)), np.linspace(ymin, ymax, int(ny))


def read_grid_csv(path: str | Path, value_column: str = "concentration") -> Grid:
    """Read a long-format grid CSV with columns ``x, y, <value_column>``.

    The rows may be in any order but must cover every node of a regular grid
    exactly once.  Empty value cells are read as ``NaN`` (no estimate).
    """
    table = pd.read_csv(path)
    missing = [c for c in ("x", "y", value_column) if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: missing grid column(s) {missing}")
    for column in ("x", "y", value_column):
        table[column] = pd.to_numeric(table[column], errors="raise")
    xs = np.sort(table["x"].unique())
    ys = np.sort(table["y"].unique())
    if len(table) != xs.size * ys.size or table.duplicated(["x", "y"]).any():
        raise ValueError(
            f"{path}: rows do not form a complete regular grid "
            f"({len(table)} rows for {xs.size} x {ys.size} nodes)"
        )
    ordered = table.sort_values(["y", "x"])
    values = ordered[value_column].to_numpy(dtype=float).reshape(ys.size, xs.size)
    try:
        return Grid(xs, ys, values)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def validate_wells(table: pd.DataFrame) -> pd.DataFrame:
    """Validate a monitoring-well table and return a cleaned copy.

    Required columns are ``well_id, x, y, concentration`` (x, y in local site
    metres, concentration in mg/L).  An optional ``z`` column gives the
    sample depth relative to the source centre plane [m].
    """
    missing = [c for c in WELL_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"well table is missing column(s) {missing}")
    if len(table) == 0:
        raise ValueError("well table contains no rows")
    out = table.copy()
    out["well_id"] = out["well_id"].astype(str)
    numeric = ["x", "y", "concentration"] + (["z"] if "z" in out.columns else [])
    for column in numeric:
        try:
            out[column] = pd.to_numeric(out[column], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"well column '{column}' must be numeric: {exc}") from exc
        if not np.all(np.isfinite(out[column].to_numpy())):
            raise ValueError(f"well column '{column}' contains missing or non-finite values")
    if (out["concentration"] < 0).any():
        raise ValueError("well concentrations must be non-negative")
    return out.reset_index(drop=True)


def read_wells_csv(path: str | Path) -> pd.DataFrame:
    """Read and validate a monitoring-well CSV (see :func:`validate_wells`)."""
    try:
        return validate_wells(pd.read_csv(path))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
