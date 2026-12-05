"""Spatial interpolation of monitoring-well concentrations.

Two interpolators are provided, both using all wells for every prediction
(global neighbourhood):

Inverse-distance weighting (IDW)::

    z*(s0) = sum_i w_i z_i / sum_i w_i,      w_i = 1 / d(s0, s_i)^p

Ordinary kriging (OK) with a fitted semivariogram ``gamma(h)``::

    z*(s0) = sum_i w_i z_i
    [ Gamma  1 ] [ w  ]   [ gamma0 ]
    [ 1^T    0 ] [ mu ] = [   1    ]
    sigma_ok^2(s0) = w^T gamma0 + mu

where ``Gamma_ij = gamma(|s_i - s_j|)``, ``gamma0_i = gamma(|s_i - s0|)`` and
``mu`` is the Lagrange multiplier that enforces ``sum_i w_i = 1``.

Semivariogram models (``c0`` nugget, ``c`` partial sill, ``a`` range,
``gamma(0) = 0``)::

    spherical:    gamma(h) = c0 + c [1.5 h/a - 0.5 (h/a)^3]   for 0 < h < a
                  gamma(h) = c0 + c                           for h >= a
    exponential:  gamma(h) = c0 + c [1 - exp(-3 h / a)]       (a = practical range)

Because ``gamma(0) = 0`` both interpolators honour the data exactly at the
well locations.

Coordinates are local site coordinates in metres; concentrations are in mg/L.
With ``log_transform=True`` the interpolation is carried out on
``ln(concentration)`` and back-transformed with ``exp``; no lognormal bias
correction is applied, so the kriged surface estimates the local median
rather than the mean, and the kriging variance refers to ``ln`` units.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.spatial import Delaunay, QhullError

from .sitedata import Grid, validate_wells

VARIOGRAM_MODELS: tuple[str, ...] = ("spherical", "exponential")
METHODS: tuple[str, ...] = ("idw", "ok")


@dataclass(frozen=True)
class Variogram:
    """A fitted semivariogram model.

    Attributes
    ----------
    model : str
        ``"spherical"`` or ``"exponential"``.
    nugget : float
        Nugget ``c0`` (squared data units), >= 0.
    psill : float
        Partial sill ``c`` (squared data units), > 0.
    range : float
        Range ``a`` [m], > 0 (practical range for the exponential model).
    """

    model: str
    nugget: float
    psill: float
    range: float

    def __post_init__(self) -> None:
        if self.model not in VARIOGRAM_MODELS:
            raise ValueError(f"variogram model must be one of {VARIOGRAM_MODELS}, got {self.model!r}")
        if self.nugget < 0 or self.psill <= 0 or self.range <= 0:
            raise ValueError("variogram needs nugget >= 0, psill > 0 and range > 0")

    def __call__(self, h: ArrayLike) -> np.ndarray:
        """Evaluate ``gamma(h)`` for separation distances ``h`` [m]."""
        h = np.asarray(h, dtype=float)
        if self.model == "spherical":
            r = np.minimum(h / self.range, 1.0)
            structure = 1.5 * r - 0.5 * r**3
        else:
            structure = 1.0 - np.exp(-3.0 * h / self.range)
        return np.where(h > 0, self.nugget + self.psill * structure, 0.0)

    def to_dict(self) -> dict[str, Any]:
        """Return the model as a plain ``dict`` (JSON serialisable)."""
        return asdict(self)


@dataclass(frozen=True)
class InterpolationResult:
    """Output of :func:`interpolate_wells`.

    Attributes
    ----------
    grid : Grid
        Interpolated concentrations [mg/L].
    variance : Grid or None
        Ordinary-kriging variance (squared data units; ``ln`` units when
        ``log_transform`` is set); ``None`` for IDW.
    variogram : Variogram or None
        Fitted semivariogram; ``None`` for IDW.
    method : str
        ``"idw"`` or ``"ok"``.
    log_transform : bool
        Whether interpolation was done on ``ln(concentration)``.
    """

    grid: Grid
    variance: Grid | None
    variogram: Variogram | None
    method: str
    log_transform: bool


def _as_points(xy: ArrayLike, name: str) -> np.ndarray:
    points = np.asarray(xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2)")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} contains non-finite coordinates")
    return points


def _check_data(xy: ArrayLike, values: ArrayLike, minimum: int = 2) -> tuple[np.ndarray, np.ndarray]:
    points = _as_points(xy, "xy")
    data = np.asarray(values, dtype=float)
    if data.shape != (points.shape[0],):
        raise ValueError("values must be 1-D with one entry per data point")
    if not np.all(np.isfinite(data)):
        raise ValueError("values contain non-finite entries")
    if points.shape[0] < minimum:
        raise ValueError(f"at least {minimum} data points are required, got {points.shape[0]}")
    if np.unique(points, axis=0).shape[0] != points.shape[0]:
        raise ValueError("duplicate data point coordinates; average or remove co-located samples")
    return points, data


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix of shape ``(len(a), len(b))`` [m]."""
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1))


def idw(xy: ArrayLike, values: ArrayLike, targets: ArrayLike, power: float = 2.0) -> np.ndarray:
    """Inverse-distance-weighted prediction.

    Parameters
    ----------
    xy : array_like, shape (n, 2)
        Data point coordinates [m].
    values : array_like, shape (n,)
        Data values.
    targets : array_like, shape (m, 2)
        Prediction locations [m].
    power : float, optional
        Distance exponent ``p`` (> 0, default 2).

    Returns
    -------
    numpy.ndarray, shape (m,)
        Predictions; equal to the data value at a data location.
    """
    points, data = _check_data(xy, values, minimum=1)
    target_points = _as_points(targets, "targets")
    if not np.isfinite(power) or power <= 0:
        raise ValueError("IDW power must be > 0")
    dist = _distances(target_points, points)
    coincident = dist == 0
    weights = 1.0 / np.where(coincident, 1.0, dist) ** power
    on_data = coincident.any(axis=1)
    weights[on_data] = coincident[on_data].astype(float)
    return (weights * data).sum(axis=1) / weights.sum(axis=1)


def empirical_variogram(
    xy: ArrayLike, values: ArrayLike, n_lags: int = 10, max_dist: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the isotropic empirical semivariogram.

    ``gamma(h_k) = 1 / (2 N_k) * sum over pairs in lag bin k of (z_i - z_j)^2``

    Parameters
    ----------
    xy, values : array_like
        Data coordinates [m] and values.
    n_lags : int, optional
        Number of equal-width lag bins between 0 and ``max_dist``.
    max_dist : float, optional
        Largest pair separation used [m]; defaults to half the largest
        separation in the data set.

    Returns
    -------
    lags, gamma, counts : numpy.ndarray
        Mean pair separation [m], semivariance and number of pairs for each
        non-empty lag bin.
    """
    points, data = _check_data(xy, values, minimum=3)
    if int(n_lags) != n_lags or n_lags < 1:
        raise ValueError("n_lags must be a positive integer")
    rows, cols = np.triu_indices(points.shape[0], k=1)
    separation = _distances(points, points)[rows, cols]
    semivariance = 0.5 * (data[rows] - data[cols]) ** 2
    if max_dist is None:
        max_dist = 0.5 * float(separation.max())
    if not np.isfinite(max_dist) or max_dist <= 0:
        raise ValueError("max_dist must be > 0")
    edges = np.linspace(0.0, max_dist, int(n_lags) + 1)
    bins = np.minimum(np.digitize(separation, edges) - 1, int(n_lags) - 1)
    usable = separation <= max_dist
    lags, gamma, counts = [], [], []
    for k in range(int(n_lags)):
        members = usable & (bins == k)
        if members.any():
            lags.append(separation[members].mean())
            gamma.append(semivariance[members].mean())
            counts.append(members.sum())
    return np.array(lags), np.array(gamma), np.array(counts, dtype=int)


def fit_variogram(
    xy: ArrayLike,
    values: ArrayLike,
    model: str = "spherical",
    n_lags: int = 10,
    max_dist: float | None = None,
) -> Variogram:
    """Fit a semivariogram model to the empirical semivariogram.

    Nugget, partial sill and range are estimated by bounded least squares
    (``scipy.optimize.least_squares``) with each lag bin weighted by the
    square root of its pair count.

    Raises
    ------
    ValueError
        If fewer than three lag bins contain pairs or the data show no
        variability.
    """
    if model not in VARIOGRAM_MODELS:
        raise ValueError(f"variogram model must be one of {VARIOGRAM_MODELS}, got {model!r}")
    lags, gamma, counts = empirical_variogram(xy, values, n_lags=n_lags, max_dist=max_dist)
    if lags.size < 3:
        raise ValueError("at least three non-empty lag bins are needed to fit a variogram")
    gamma_max = float(gamma.max())
    if gamma_max <= 0:
        raise ValueError("data values show no variability; a variogram cannot be fitted")
    lag_max = float(lags.max())
    weights = np.sqrt(counts)

    def residuals(theta: np.ndarray) -> np.ndarray:
        trial = Variogram(model, theta[0] * gamma_max, theta[1] * gamma_max, theta[2] * lag_max)
        return weights * (trial(lags) - gamma) / gamma_max

    nugget0 = 0.5 * min(float(gamma[0]), 0.5 * gamma_max) / gamma_max
    start = np.array([nugget0, max(1.0 - nugget0, 0.1), 0.5])
    lower = np.array([0.0, 1e-9, 0.1 * float(lags.min()) / lag_max])
    upper = np.array([1.0, 10.0, 5.0])
    solution = least_squares(residuals, np.clip(start, lower, upper), bounds=(lower, upper))
    nugget, psill, range_ = solution.x
    return Variogram(model, float(nugget * gamma_max), float(psill * gamma_max), float(range_ * lag_max))


def kriging_weights(
    xy: ArrayLike, targets: ArrayLike, variogram: Variogram
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the ordinary-kriging system for a set of prediction locations.

    Parameters
    ----------
    xy : array_like, shape (n, 2)
        Data point coordinates [m].
    targets : array_like, shape (m, 2)
        Prediction locations [m].
    variogram : Variogram
        Semivariogram model.

    Returns
    -------
    weights : numpy.ndarray, shape (m, n)
        Kriging weights; every row sums to 1.
    multipliers : numpy.ndarray, shape (m,)
        Lagrange multipliers ``mu``.
    variance : numpy.ndarray, shape (m,)
        Ordinary-kriging variance ``w^T gamma0 + mu`` (clipped at 0).
    """
    points = _as_points(xy, "xy")
    target_points = _as_points(targets, "targets")
    n = points.shape[0]
    if n < 2:
        raise ValueError("ordinary kriging needs at least 2 data points")
    if np.unique(points, axis=0).shape[0] != n:
        raise ValueError("duplicate data point coordinates; average or remove co-located samples")
    system = np.ones((n + 1, n + 1))
    system[:n, :n] = variogram(_distances(points, points))
    system[n, n] = 0.0
    rhs = np.ones((n + 1, target_points.shape[0]))
    rhs[:n] = variogram(_distances(points, target_points))
    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"ordinary-kriging system is singular: {exc}") from exc
    weights = solution[:n].T
    multipliers = solution[n]
    variance = np.maximum((weights * rhs[:n].T).sum(axis=1) + multipliers, 0.0)
    return weights, multipliers, variance


def ordinary_kriging(
    xy: ArrayLike, values: ArrayLike, targets: ArrayLike, variogram: Variogram
) -> tuple[np.ndarray, np.ndarray]:
    """Ordinary-kriging prediction and variance at ``targets``.

    Returns
    -------
    prediction, variance : numpy.ndarray, shape (m,)
        ``z* = W z`` and the kriging variance (squared data units).
    """
    points, data = _check_data(xy, values)
    weights, _, variance = kriging_weights(points, targets, variogram)
    return weights @ data, variance


def _transform(values: np.ndarray, log_transform: bool) -> np.ndarray:
    if not log_transform:
        return values
    if np.any(values <= 0):
        raise ValueError(
            "log_transform requires strictly positive concentrations; replace "
            "non-detects by a positive value (e.g. the reporting limit) first"
        )
    return np.log(values)


def _well_arrays(wells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    table = validate_wells(wells)
    return table[["x", "y"]].to_numpy(dtype=float), table["concentration"].to_numpy(dtype=float)


def interpolate_wells(
    wells: pd.DataFrame,
    x: ArrayLike,
    y: ArrayLike,
    method: str = "ok",
    power: float = 2.0,
    variogram_model: str = "spherical",
    log_transform: bool = False,
    n_lags: int = 10,
    max_dist: float | None = None,
    clip_to_hull: bool = False,
) -> InterpolationResult:
    """Interpolate well concentrations onto a regular grid.

    Parameters
    ----------
    wells : pandas.DataFrame
        Table with columns ``well_id, x, y, concentration`` (site metres, mg/L).
    x, y : array_like
        1-D node coordinates of the output grid [m].
    method : {"ok", "idw"}
        Ordinary kriging or inverse-distance weighting.
    power : float
        IDW exponent (ignored for kriging).
    variogram_model : {"spherical", "exponential"}
        Semivariogram model fitted for kriging.
    log_transform : bool
        Interpolate ``ln(concentration)`` and back-transform with ``exp``.
    n_lags, max_dist
        Empirical-variogram binning, see :func:`empirical_variogram`.
    clip_to_hull : bool
        Set nodes outside the convex hull of the wells to ``NaN`` so that the
        result contains no extrapolation beyond the monitored area.  Away
        from the wells both interpolators drift towards an average of the
        data, which is not evidence of contamination there.

    Returns
    -------
    InterpolationResult
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    points, raw = _well_arrays(wells)
    data = _transform(raw, log_transform)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xx, yy = np.meshgrid(x, y)
    targets = np.column_stack([xx.ravel(), yy.ravel()])
    variogram = None
    variance = None
    if method == "idw":
        prediction = idw(points, data, targets, power=power)
    else:
        variogram = fit_variogram(points, data, model=variogram_model, n_lags=n_lags, max_dist=max_dist)
        prediction, kriging_variance = ordinary_kriging(points, data, targets, variogram)
    if log_transform:
        prediction = np.exp(prediction)
    if clip_to_hull:
        try:
            outside = Delaunay(points).find_simplex(targets) < 0
        except QhullError as exc:
            raise ValueError(f"cannot build the convex hull of the wells: {exc}") from exc
        prediction = np.where(outside, np.nan, prediction)
        if method == "ok":
            kriging_variance = np.where(outside, np.nan, kriging_variance)
    if method == "ok":
        variance = Grid(x, y, kriging_variance.reshape(xx.shape))
    return InterpolationResult(
        Grid(x, y, prediction.reshape(xx.shape)), variance, variogram, method, log_transform
    )


def leave_one_out(
    wells: pd.DataFrame,
    method: str = "ok",
    power: float = 2.0,
    variogram_model: str = "spherical",
    log_transform: bool = False,
    n_lags: int = 10,
    max_dist: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Leave-one-out cross-validation of an interpolator.

    Each well is removed in turn and predicted from the remaining wells.  For
    kriging the semivariogram is fitted once to all wells and kept fixed (it
    is not refitted for every left-out well).

    Returns
    -------
    table : pandas.DataFrame
        Columns ``well_id, x, y, observed, predicted, error`` with
        ``error = predicted - observed`` [mg/L].
    stats : dict
        ``n``, ``rmse = sqrt(mean(error^2))`` and ``me = mean(error)``, both in
        mg/L (computed after back-transformation when ``log_transform`` is set).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    table = validate_wells(wells)
    points, raw = _well_arrays(table)
    if points.shape[0] < 3:
        raise ValueError("leave-one-out cross-validation needs at least 3 wells")
    data = _transform(raw, log_transform)
    variogram = None
    if method == "ok":
        variogram = fit_variogram(points, data, model=variogram_model, n_lags=n_lags, max_dist=max_dist)
    predicted = np.empty(points.shape[0])
    for i in range(points.shape[0]):
        keep = np.arange(points.shape[0]) != i
        target = points[i : i + 1]
        if variogram is None:
            predicted[i] = idw(points[keep], data[keep], target, power=power)[0]
        else:
            predicted[i] = ordinary_kriging(points[keep], data[keep], target, variogram)[0][0]
    if log_transform:
        predicted = np.exp(predicted)
    error = predicted - raw
    report = pd.DataFrame(
        {
            "well_id": table["well_id"],
            "x": points[:, 0],
            "y": points[:, 1],
            "observed": raw,
            "predicted": predicted,
            "error": error,
        }
    )
    stats = {
        "n": int(error.size),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "me": float(np.mean(error)),
    }
    return report, stats
