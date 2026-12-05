"""Plume delineation on a concentration grid.

The plume is the region where the gridded concentration is at or above a
*user-supplied* threshold (for example a screening level chosen by the user
for the relevant jurisdiction and compound; no regulatory value is built in).

Reported quantities (grid coordinates are local site coordinates in metres,
concentrations in mg/L = g/m^3):

* ``area_m2`` - area enclosed by the threshold contour (outer rings minus
  holes), from linear interpolation between grid nodes (shoelace formula).
* ``length_m`` - largest extent of a single plume part measured along the
  groundwater flow direction: ``max(s) - min(s)`` with
  ``s = x cos(theta) + y sin(theta)`` over the boundary vertices of that part.
* ``centroid`` - concentration-weighted centre of mass of the nodes at or
  above the threshold: ``sum(w C x) / sum(w C)`` (same for y).
* ``dissolved_mass_kg`` - dissolved-phase mass inside the plume::

      M = n * b * sum_over_plume_nodes(w_ij * C_ij) / 1000     [kg]

  with porosity ``n`` [-], saturated plume thickness ``b`` [m] and node
  weights ``w_ij`` [m^2] (``dx * dy``, halved on grid edges, quartered at
  corners).  This assumes the gridded concentration applies uniformly over
  the thickness ``b`` and excludes sorbed and non-aqueous-phase mass.

Grid nodes holding ``NaN`` (no estimate, e.g. outside the convex hull of the
wells) are treated as not assessed: they are never part of the plume and the
result flags a plume that reaches them as truncated.

The boundary can be exported as GeoJSON.  The coordinates written are the
local site coordinates in metres, *not* WGS 84 longitude/latitude as RFC 7946
assumes; GIS software must be told the site coordinate system explicitly.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from contourpy import FillType, contour_generator

from .sitedata import Grid

COORDINATE_NOTE = "local site coordinates in metres (not WGS 84 longitude/latitude)"


@dataclass(frozen=True)
class PlumeDelineation:
    """Result of :func:`delineate`.

    Attributes
    ----------
    threshold : float
        Concentration threshold used [mg/L].
    flow_direction_deg : float
        Flow direction used for the length, degrees counter-clockwise from +x.
    area_m2 : float
        Plume area [m^2].
    length_m : float
        Maximum along-flow extent of a single plume part [m].
    centroid : tuple of float or None
        Concentration-weighted centre of mass ``(x, y)`` [m]; ``None`` if no
        node reaches the threshold.
    max_concentration : float
        Largest gridded concentration [mg/L].
    dissolved_mass_kg : float or None
        Dissolved mass [kg]; ``None`` unless porosity and thickness were given.
    n_parts : int
        Number of separate plume polygons.
    touches_grid_edge : bool
        ``True`` if the plume reaches the edge of the grid or a node without
        a value (``NaN``), in which case the plume is truncated there and
        area, length and mass are underestimates.
    polygons : list of list of numpy.ndarray
        One entry per plume part; each is a list of closed rings of shape
        ``(k, 2)``: first the exterior ring (counter-clockwise), then any
        holes (clockwise).
    """

    threshold: float
    flow_direction_deg: float
    area_m2: float
    length_m: float
    centroid: tuple[float, float] | None
    max_concentration: float
    dissolved_mass_kg: float | None
    n_parts: int
    touches_grid_edge: bool
    polygons: list[list[np.ndarray]]

    def summary(self) -> dict[str, Any]:
        """Return the scalar results as a JSON-serialisable ``dict``."""
        return {
            "threshold_mg_per_L": self.threshold,
            "flow_direction_deg": self.flow_direction_deg,
            "area_m2": self.area_m2,
            "length_m": self.length_m,
            "centroid_x_m": None if self.centroid is None else self.centroid[0],
            "centroid_y_m": None if self.centroid is None else self.centroid[1],
            "max_concentration_mg_per_L": self.max_concentration,
            "dissolved_mass_kg": self.dissolved_mass_kg,
            "n_parts": self.n_parts,
            "touches_grid_edge": self.touches_grid_edge,
        }


def _signed_area(ring: np.ndarray) -> float:
    """Shoelace area of a closed ring [m^2]; positive when counter-clockwise."""
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def extract_polygons(grid: Grid, threshold: float) -> list[list[np.ndarray]]:
    """Extract the polygons enclosing ``grid.values >= threshold``.

    Contours are traced with ``contourpy`` (the contour engine used by
    matplotlib) using linear interpolation between nodes; polygons are closed
    along the grid edge, or along the limit of the non-``NaN`` nodes, where
    the plume leaves the area with values.

    Returns
    -------
    list of list of numpy.ndarray
        See :attr:`PlumeDelineation.polygons`.
    """
    if not np.isfinite(threshold):
        raise ValueError("threshold must be a finite number")
    if np.all(np.isnan(grid.values)):
        raise ValueError("grid contains no values")
    highest = float(np.nanmax(grid.values))
    if highest < threshold:
        return []
    upper = highest + max(1.0, abs(highest))
    xx, yy = grid.mesh()
    generator = contour_generator(
        x=xx, y=yy, z=np.ma.masked_invalid(grid.values), fill_type=FillType.OuterOffset
    )
    point_sets, offset_sets = generator.filled(threshold, upper)
    polygons: list[list[np.ndarray]] = []
    for points, offsets in zip(point_sets, offset_sets):
        rings: list[np.ndarray] = []
        for k in range(len(offsets) - 1):
            ring = np.asarray(points[offsets[k] : offsets[k + 1]], dtype=float)
            if not np.array_equal(ring[0], ring[-1]):
                ring = np.vstack([ring, ring[:1]])
            area = _signed_area(ring)
            if ring.shape[0] < 4 or area == 0.0:
                if k == 0:
                    break
                continue
            wants_ccw = k == 0
            if (area > 0) != wants_ccw:
                ring = ring[::-1]
            rings.append(ring)
        if rings:
            polygons.append(rings)
    return polygons


def _node_weights(grid: Grid) -> np.ndarray:
    """Trapezoidal node areas [m^2], shape ``(ny, nx)``."""
    wx = np.full(grid.x.size, grid.dx)
    wy = np.full(grid.y.size, grid.dy)
    wx[[0, -1]] *= 0.5
    wy[[0, -1]] *= 0.5
    return np.outer(wy, wx)


def delineate(
    grid: Grid,
    threshold: float,
    flow_direction_deg: float = 0.0,
    porosity: float | None = None,
    thickness: float | None = None,
) -> PlumeDelineation:
    """Delineate the plume above a threshold on a concentration grid.

    Parameters
    ----------
    grid : Grid
        Concentrations [mg/L] on a regular grid in site coordinates [m].
    threshold : float
        User-supplied concentration threshold [mg/L].
    flow_direction_deg : float, optional
        Groundwater flow direction, degrees counter-clockwise from the site
        ``+x`` axis; used for ``length_m``.
    porosity : float, optional
        Effective porosity ``n`` [-], in (0, 1].
    thickness : float, optional
        Saturated thickness ``b`` occupied by the plume [m], > 0.

    Returns
    -------
    PlumeDelineation
        See the module docstring for the definitions and equations.
    """
    if not np.isfinite(flow_direction_deg):
        raise ValueError("flow_direction_deg must be finite")
    if (porosity is None) != (thickness is None):
        raise ValueError("porosity and thickness must be given together")
    if porosity is not None and thickness is not None:
        if not 0 < porosity <= 1:
            raise ValueError("porosity must be in the interval (0, 1]")
        if not thickness > 0:
            raise ValueError("thickness must be > 0")

    polygons = extract_polygons(grid, threshold)
    theta = math.radians(flow_direction_deg)
    area = 0.0
    length = 0.0
    for rings in polygons:
        area += sum(_signed_area(ring) for ring in rings)
        along = rings[0][:, 0] * math.cos(theta) + rings[0][:, 1] * math.sin(theta)
        length = max(length, float(along.max() - along.min()))

    missing = np.isnan(grid.values)
    values = np.where(missing, 0.0, grid.values)
    inside = ~missing & (values >= threshold)
    weighted = np.where(inside, values * _node_weights(grid), 0.0)
    total = float(weighted.sum())
    centroid = None
    if inside.any() and total > 0:
        xx, yy = grid.mesh()
        centroid = (float((weighted * xx).sum() / total), float((weighted * yy).sum() / total))
    mass = None
    if porosity is not None and thickness is not None:
        mass = porosity * thickness * total / 1000.0
    limit = np.zeros_like(missing)
    limit[[0, -1], :] = True
    limit[:, [0, -1]] = True
    limit[1:] |= missing[:-1]
    limit[:-1] |= missing[1:]
    limit[:, 1:] |= missing[:, :-1]
    limit[:, :-1] |= missing[:, 1:]
    edge = bool((inside & limit).any())
    return PlumeDelineation(
        threshold=float(threshold),
        flow_direction_deg=float(flow_direction_deg),
        area_m2=float(area),
        length_m=length,
        centroid=centroid,
        max_concentration=float(np.nanmax(grid.values)),
        dissolved_mass_kg=mass,
        n_parts=len(polygons),
        touches_grid_edge=edge,
        polygons=polygons,
    )


def plume_feature(
    plume: PlumeDelineation, properties: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Build one GeoJSON Feature (Polygon or MultiPolygon) for a plume.

    Returns ``None`` when the plume is empty.  ``properties`` are added to the
    scalar results from :meth:`PlumeDelineation.summary`.
    """
    if not plume.polygons:
        return None
    coordinates = [[ring.tolist() for ring in rings] for rings in plume.polygons]
    if len(coordinates) == 1:
        geometry = {"type": "Polygon", "coordinates": coordinates[0]}
    else:
        geometry = {"type": "MultiPolygon", "coordinates": coordinates}
    merged = {**plume.summary(), **dict(properties or {})}
    return {"type": "Feature", "properties": merged, "geometry": geometry}


def feature_collection(features: Iterable[dict[str, Any] | None]) -> dict[str, Any]:
    """Wrap features (skipping ``None``) in a GeoJSON FeatureCollection.

    A non-standard top-level member ``coordinate_system`` records that the
    coordinates are local site metres.
    """
    return {
        "type": "FeatureCollection",
        "coordinate_system": COORDINATE_NOTE,
        "features": [feature for feature in features if feature is not None],
    }


def to_geojson(plume: PlumeDelineation, properties: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the plume boundary as a GeoJSON FeatureCollection ``dict``.

    The collection holds one Feature, or none if no node reaches the threshold.
    """
    return feature_collection([plume_feature(plume, properties)])


def write_geojson(path: str | Path, collection: Mapping[str, Any]) -> None:
    """Write a GeoJSON ``dict`` to ``path`` as UTF-8 JSON."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(collection, handle, indent=2, allow_nan=False)
        handle.write("\n")
