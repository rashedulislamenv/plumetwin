"""Domenico (1987) analytical solution for 3-D dissolved-phase transport.

Model
-----
A vertical planar source of width ``Y`` and thickness ``Z`` sits at
``x = 0``, centred on ``y = 0, z = 0``, and holds a constant concentration
``C0`` from ``t = 0`` onwards.  Groundwater flows uniformly in the ``+x``
direction with seepage velocity ``vs``.  With linear equilibrium sorption
(retardation factor ``R``), first-order decay (rate ``lam``) and dispersivities
``ax, ay, az`` the Domenico (1987) solution is::

    C(x, y, z, t) = (C0 / 8)
        * exp{ x / (2 ax) * [1 - sqrt(1 + 4 lam ax / v)] }
        * erfc{ [x - v t sqrt(1 + 4 lam ax / v)] / [2 sqrt(ax v t)] }
        * { erf[(y + Y/2) / (2 sqrt(ay x))] - erf[(y - Y/2) / (2 sqrt(ay x))] }
        * { erf[(z + Z/2) / (2 sqrt(az x))] - erf[(z - Z/2) / (2 sqrt(az x))] }

    with  v = vs / R   (retarded contaminant velocity)

Units: lengths in m, time in days, ``vs`` in m/day, ``lam`` in 1/day,
concentrations in mg/L.  Any other consistent unit set works numerically, but
the rest of the package labels its output with these units.

Conventions and simplifications
-------------------------------
* Using ``v = vs / R`` together with an unscaled ``lam`` means the decay rate
  is applied to the dissolved and the sorbed phase alike (the convention of
  BIOSCREEN-type screening models).
* The source concentration is constant in time (no source depletion).
* The solution is only defined for ``x >= 0``; this implementation returns
  zero upgradient of the source plane (``x < 0``) and for ``t = 0``.
* ``z`` is measured from the centre of the source.  A source of thickness
  ``b`` that starts at the water table and can only spread downwards can be
  represented in the usual way by passing ``source_thickness = 2 b`` and
  measuring ``z`` downwards from the water table (the water table then acts
  as a mirror plane).

Known approximation error
-------------------------
The Domenico solution is *approximate*, not an exact solution of the
advection-dispersion equation.  It multiplies a truncated 1-D solution (only
the first term of the Ogata-Banks / Bear solution is kept) by transverse
spreading terms in which travel time is replaced by ``x / v``.  It is exact
only in the limit of zero longitudinal dispersivity.  Published comparisons
with the exact solution for a patch source (Wexler, 1992) report that the
error is small on the plume centreline for advection-dominated cases (high
Peclet number ``x / ax``) and behind the advective front, and that it grows
with longitudinal dispersivity, off the centreline and near or beyond the
advective front, where concentrations are typically under-predicted and the
error can be large (Guyonnet and Neville, 2004; Srinivasan et al., 2007;
West et al., 2007).  Treat results as screening-level estimates.

References
----------
Domenico, P.A. (1987). An analytical model for multidimensional transport of
    a decaying contaminant species. Journal of Hydrology 91, 49-58.
Guyonnet, D., Neville, C. (2004). Dimensionless analysis of two analytical
    solutions for 3-D solute transport in groundwater. Journal of Contaminant
    Hydrology 75, 141-153.
Newell, C.J., McLeod, R.K., Gonzales, J.R. (1996). BIOSCREEN Natural
    Attenuation Decision Support System, User's Manual. EPA/600/R-96/087.
Srinivasan, V., Clement, T.P., Lee, K.K. (2007). Domenico solution - is it
    valid? Ground Water 45, 136-146.
West, M.R., Kueper, B.H., Ungs, M.J. (2007). On the use and error of
    approximation in the Domenico (1987) solution. Ground Water 45, 126-135.
Wexler, E.J. (1992). Analytical solutions for one-, two-, and
    three-dimensional solute transport in ground-water systems with uniform
    flow. USGS TWRI Book 3, Chapter B7.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import erf, erfc

from .sitedata import Grid


@dataclass(frozen=True)
class TransportParameters:
    """Parameters of the Domenico model.

    Attributes
    ----------
    source_concentration : float
        Constant source concentration ``C0`` [mg/L], > 0.
    velocity : float
        Groundwater seepage (average linear) velocity ``vs`` [m/day], > 0.
    alpha_x : float
        Longitudinal dispersivity [m], > 0.
    alpha_y : float
        Horizontal transverse dispersivity [m], >= 0.
    alpha_z : float
        Vertical transverse dispersivity [m], >= 0.
    source_width : float
        Source width ``Y`` perpendicular to flow [m], > 0.
    source_thickness : float
        Source thickness ``Z`` [m], > 0.
    retardation : float
        Retardation factor ``R`` [-], >= 1.
    decay_rate : float
        First-order decay rate ``lam`` [1/day], >= 0.
    """

    source_concentration: float
    velocity: float
    alpha_x: float
    alpha_y: float
    alpha_z: float
    source_width: float
    source_thickness: float
    retardation: float = 1.0
    decay_rate: float = 0.0

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
                raise ValueError(f"parameter '{item.name}' must be a number, got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"parameter '{item.name}' must be finite, got {value!r}")
            object.__setattr__(self, item.name, float(value))
        for name in ("source_concentration", "velocity", "alpha_x", "source_width", "source_thickness"):
            if getattr(self, name) <= 0:
                raise ValueError(f"parameter '{name}' must be > 0, got {getattr(self, name)}")
        for name in ("alpha_y", "alpha_z", "decay_rate"):
            if getattr(self, name) < 0:
                raise ValueError(f"parameter '{name}' must be >= 0, got {getattr(self, name)}")
        if self.retardation < 1:
            raise ValueError(f"parameter 'retardation' must be >= 1, got {self.retardation}")

    def to_dict(self) -> dict[str, float]:
        """Return the parameters as a plain ``dict`` (JSON serialisable)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TransportParameters":
        """Build parameters from a mapping, rejecting unknown or missing keys."""
        names = [item.name for item in fields(cls)]
        unknown = sorted(set(data) - set(names))
        if unknown:
            raise ValueError(f"unknown transport parameter(s): {unknown}")
        required = names[:7]
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"missing transport parameter(s): {missing}")
        return cls(**{name: data[name] for name in names if name in data})

    def with_values(self, **changes: float) -> "TransportParameters":
        """Return a validated copy with some parameters replaced."""
        return replace(self, **changes)


@dataclass(frozen=True)
class SiteFrame:
    """Placement of the model axes in local site coordinates.

    Attributes
    ----------
    source_x, source_y : float
        Site coordinates [m] of the centre of the source plane.
    flow_direction_deg : float
        Groundwater flow direction in degrees, measured counter-clockwise
        from the site ``+x`` axis (0 = flow towards ``+x``, 90 = towards
        ``+y``).
    """

    source_x: float = 0.0
    source_y: float = 0.0
    flow_direction_deg: float = 0.0

    def __post_init__(self) -> None:
        for item in fields(self):
            value = float(getattr(self, item.name))
            if not math.isfinite(value):
                raise ValueError(f"site frame value '{item.name}' must be finite")
            object.__setattr__(self, item.name, value)

    def to_model(self, x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Convert site coordinates to model coordinates.

        Returns ``(xm, ym)`` where ``xm`` is the distance downgradient of the
        source plane and ``ym`` the transverse offset from the plume axis [m].
        """
        theta = math.radians(self.flow_direction_deg)
        dx = np.asarray(x, dtype=float) - self.source_x
        dy = np.asarray(y, dtype=float) - self.source_y
        return (
            dx * math.cos(theta) + dy * math.sin(theta),
            -dx * math.sin(theta) + dy * math.cos(theta),
        )

    def to_site(self, xm: ArrayLike, ym: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Convert model coordinates back to site coordinates (inverse of ``to_model``)."""
        theta = math.radians(self.flow_direction_deg)
        xm = np.asarray(xm, dtype=float)
        ym = np.asarray(ym, dtype=float)
        return (
            self.source_x + xm * math.cos(theta) - ym * math.sin(theta),
            self.source_y + xm * math.sin(theta) + ym * math.cos(theta),
        )

    def to_dict(self) -> dict[str, float]:
        """Return the frame as a plain ``dict`` (JSON serialisable)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SiteFrame":
        """Build a frame from a mapping, rejecting unknown keys."""
        names = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"unknown site frame key(s): {unknown}")
        return cls(**dict(data))


def _limit_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Return ``numerator / denominator`` using its limit where the denominator is 0.

    For a zero denominator the result is ``+inf``, ``-inf`` or ``0`` according
    to the sign of the numerator, which is the correct limit for the ``erf`` /
    ``erfc`` arguments of the Domenico solution as ``x -> 0`` or as a
    dispersivity tends to zero.
    """
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    out = np.zeros(numerator.shape, dtype=float)
    positive = denominator > 0
    out[positive] = numerator[positive] / denominator[positive]
    at_limit = ~positive
    out[at_limit & (numerator > 0)] = np.inf
    out[at_limit & (numerator < 0)] = -np.inf
    return out


def concentration(
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    t: ArrayLike,
    params: TransportParameters,
) -> np.ndarray:
    """Evaluate the Domenico solution at points in *model* coordinates.

    Parameters
    ----------
    x : array_like
        Distance downgradient of the source plane [m].
    y : array_like
        Horizontal transverse offset from the plume axis [m].
    z : array_like
        Vertical offset from the source centre [m].
    t : array_like
        Time since the source became active [days], >= 0.
    params : TransportParameters
        Model parameters.

    Returns
    -------
    numpy.ndarray
        Concentration [mg/L] with the broadcast shape of the inputs (a NumPy
        scalar for scalar inputs).  Zero for ``x < 0`` and for ``t = 0``.

    Notes
    -----
    The equation is given in the module docstring.  Inputs broadcast against
    each other following NumPy rules.
    """
    arrays = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x, y, z, t)))
    for name, array in zip(("x", "y", "z", "t"), arrays):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"'{name}' contains non-finite values")
    shape = arrays[0].shape
    x, y, z, t = (np.atleast_1d(a) for a in arrays)
    if np.any(t < 0):
        raise ValueError("time 't' must be >= 0")

    v = params.velocity / params.retardation
    ax = params.alpha_x
    beta = math.sqrt(1.0 + 4.0 * params.decay_rate * ax / v)
    valid = (x >= 0) & (t > 0)
    xs = np.where(valid, x, 0.0)

    longitudinal = np.exp(xs / (2.0 * ax) * (1.0 - beta)) * erfc(
        _limit_ratio(xs - v * t * beta, 2.0 * np.sqrt(ax * v * t))
    )
    spread_y = 2.0 * np.sqrt(params.alpha_y * xs)
    spread_z = 2.0 * np.sqrt(params.alpha_z * xs)
    half_y = 0.5 * params.source_width
    half_z = 0.5 * params.source_thickness
    transverse = erf(_limit_ratio(y + half_y, spread_y)) - erf(_limit_ratio(y - half_y, spread_y))
    vertical = erf(_limit_ratio(z + half_z, spread_z)) - erf(_limit_ratio(z - half_z, spread_z))

    result = params.source_concentration / 8.0 * longitudinal * transverse * vertical
    return np.where(valid, result, 0.0).reshape(shape)[()]


def concentration_at_site_points(
    x: ArrayLike,
    y: ArrayLike,
    t: ArrayLike,
    params: TransportParameters,
    frame: SiteFrame,
    z: ArrayLike = 0.0,
) -> np.ndarray:
    """Evaluate the model at points given in local *site* coordinates.

    Parameters
    ----------
    x, y : array_like
        Site coordinates [m].
    t : array_like
        Time since the source became active [days].
    params : TransportParameters
        Model parameters.
    frame : SiteFrame
        Source location and flow direction.
    z : array_like, optional
        Vertical offset from the source centre [m] (default 0).

    Returns
    -------
    numpy.ndarray
        Concentration [mg/L].
    """
    xm, ym = frame.to_model(x, y)
    return concentration(xm, ym, z, t, params)


def concentration_grid(
    params: TransportParameters,
    frame: SiteFrame,
    t: float,
    x: ArrayLike,
    y: ArrayLike,
    z: float = 0.0,
) -> Grid:
    """Evaluate the model on a regular horizontal grid in site coordinates.

    Parameters
    ----------
    params : TransportParameters
        Model parameters.
    frame : SiteFrame
        Source location and flow direction.
    t : float
        Time since the source became active [days].
    x, y : array_like
        1-D node coordinates of the grid in site coordinates [m].
    z : float, optional
        Vertical offset of the horizontal slice from the source centre [m].

    Returns
    -------
    Grid
        Concentrations [mg/L] with shape ``(len(y), len(x))``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xx, yy = np.meshgrid(x, y)
    return Grid(x, y, concentration_at_site_points(xx, yy, float(t), params, frame, z=float(z)))
