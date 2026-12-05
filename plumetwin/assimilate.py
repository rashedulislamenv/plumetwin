"""Digital-twin update step: calibrate the transport model to monitoring data.

The "twin state" is a small JSON document holding the site frame (source
location, flow direction), the current transport parameters and the history
of updates.  :func:`assimilate` calibrates selected parameters to one or more
monitoring rounds and returns an updated state; :func:`forecast` uses a state
to project the plume extent at future times.

Calibration
-----------
Selected parameters ``p`` (any of source concentration [mg/L], seepage
velocity [m/day], decay rate [1/day]) are estimated by bounded nonlinear
least squares (``scipy.optimize.least_squares``, trust-region reflective) on
log-concentrations, with the search carried out in ``theta = ln(p)``::

    r_i(theta) = ln(max(C_obs_i, floor)) - ln(max(C_model_i(theta), floor))
    minimise  sum_i r_i^2   subject to   ln(lower) <= theta <= ln(upper)

``floor`` [mg/L] is a positive reporting-limit-like value that keeps
non-detects and vanishing model concentrations finite; a well where both
observation and model are at or below the floor contributes zero residual.

Approximate confidence intervals come from the linearised model at the
optimum, with Jacobian ``J = d r / d theta`` restricted to the ``k`` fitted
parameters that did not end on a bound, and ``n`` observations::

    s^2 = sum(r_i^2) / (n - k)
    Cov(theta) = s^2 (J^T J)^-1
    CI = exp(theta +/- t_{(1+conf)/2, n-k} * sqrt(diag Cov))

These intervals assume independent, identically distributed log-normal
errors and a locally linear model; they ignore errors in the parameters that
are held fixed and in the model structure.  No interval is reported for a
parameter that ends on a bound (the intervals of the others are then
conditional on it), nor for any parameter when ``n <= k`` or ``J`` is rank
deficient (parameters not identifiable from the data).

The misfit reported before and after is
``rmse_ln = sqrt(mean(r_i^2))`` in natural-log units.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats
from scipy.optimize import least_squares

from .delineate import PlumeDelineation, delineate
from .sitedata import validate_wells
from .transport import (
    SiteFrame,
    TransportParameters,
    concentration_at_site_points,
    concentration_grid,
)

FITTABLE: tuple[str, ...] = ("source_concentration", "velocity", "decay_rate")
STATE_SCHEMA = "plumetwin-state/1"
STATE_UNITS = {"length": "m", "time": "day", "concentration": "mg/L"}
DEFAULT_FLOOR = 1e-3
DEFAULT_BOUND_FACTOR = 100.0


@dataclass
class TwinState:
    """Current state of the digital twin.

    Attributes
    ----------
    site_name : str
        Free-text site label.
    frame : SiteFrame
        Source location and flow direction in site coordinates.
    params : TransportParameters
        Current transport parameters (m, day, mg/L).
    history : list of dict
        One record per assimilation update, oldest first.
    """

    site_name: str
    frame: SiteFrame
    params: TransportParameters
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the state as a JSON-serialisable ``dict``."""
        return {
            "schema": STATE_SCHEMA,
            "site_name": self.site_name,
            "units": dict(STATE_UNITS),
            "site": self.frame.to_dict(),
            "parameters": self.params.to_dict(),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TwinState":
        """Build a state from a mapping produced by :meth:`to_dict`."""
        if data.get("schema") != STATE_SCHEMA:
            raise ValueError(
                f"not a plumetwin state (expected schema {STATE_SCHEMA!r}, got {data.get('schema')!r})"
            )
        for key in ("site", "parameters"):
            if key not in data:
                raise ValueError(f"twin state is missing the '{key}' section")
        history = data.get("history", [])
        if not isinstance(history, list):
            raise ValueError("twin state 'history' must be a list")
        return cls(
            site_name=str(data.get("site_name", "")),
            frame=SiteFrame.from_dict(data["site"]),
            params=TransportParameters.from_dict(data["parameters"]),
            history=list(history),
        )

    def save(self, path: str | Path) -> None:
        """Write the state to ``path`` as JSON."""
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, allow_nan=False)
            handle.write("\n")


def load_state(path: str | Path) -> TwinState:
    """Read a twin state JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: twin state must be a JSON object")
    try:
        return TwinState.from_dict(data)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


@dataclass(frozen=True)
class MonitoringRound:
    """One monitoring round.

    Attributes
    ----------
    wells : pandas.DataFrame
        Columns ``well_id, x, y, concentration`` (site metres, mg/L) and
        optionally ``z`` (sample depth relative to the source centre [m]).
    time : float
        Sampling time in days since the source became active.
    label : str
        Free-text label of the round.
    """

    wells: pd.DataFrame
    time: float
    label: str = ""


@dataclass(frozen=True)
class CalibrationResult:
    """Output of :func:`calibrate`.

    Attributes
    ----------
    params : TransportParameters
        Parameter set with the fitted values inserted.
    fitted : dict
        Fitted parameter values by name.
    ci : dict
        ``(low, high)`` confidence interval by name, or ``None`` when it could
        not be computed.
    at_bound : dict
        Whether each fitted parameter ended on one of its bounds.
    confidence : float
        Confidence level of the intervals (e.g. 0.95).
    rmse_ln_before, rmse_ln_after : float
        Root-mean-square log-concentration residual before and after.
    n_observations : int
        Number of observations used.
    n_above_floor : int
        Number of observations above the floor.
    floor : float
        Floor concentration used [mg/L].
    success : bool
        Convergence flag from the optimiser.
    message : str
        Termination message from the optimiser.
    """

    params: TransportParameters
    fitted: dict[str, float]
    ci: dict[str, tuple[float, float] | None]
    at_bound: dict[str, bool]
    confidence: float
    rmse_ln_before: float
    rmse_ln_after: float
    n_observations: int
    n_above_floor: int
    floor: float
    success: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a JSON-serialisable ``dict``."""
        estimates = {}
        for name, value in self.fitted.items():
            interval = self.ci[name]
            estimates[name] = {
                "value": value,
                "ci_low": None if interval is None else interval[0],
                "ci_high": None if interval is None else interval[1],
                "at_bound": self.at_bound[name],
            }
        return {
            "fitted_parameters": estimates,
            "confidence_level": self.confidence,
            "rmse_ln_before": self.rmse_ln_before,
            "rmse_ln_after": self.rmse_ln_after,
            "n_observations": self.n_observations,
            "n_above_floor": self.n_above_floor,
            "floor_mg_per_L": self.floor,
            "optimizer_success": self.success,
            "optimizer_message": self.message,
        }


def _resolve_bounds(
    names: Sequence[str],
    start: np.ndarray,
    bounds: Mapping[str, tuple[float, float]] | None,
) -> tuple[np.ndarray, np.ndarray]:
    bounds = dict(bounds or {})
    unknown = sorted(set(bounds) - set(names))
    if unknown:
        raise ValueError(f"bounds given for parameter(s) that are not fitted: {unknown}")
    lower = np.empty(len(names))
    upper = np.empty(len(names))
    for i, name in enumerate(names):
        low, high = bounds.get(name, (start[i] / DEFAULT_BOUND_FACTOR, start[i] * DEFAULT_BOUND_FACTOR))
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low < high):
            raise ValueError(f"bounds for '{name}' must satisfy 0 < lower < upper, got ({low}, {high})")
        if not low <= start[i] <= high:
            raise ValueError(
                f"current value of '{name}' ({start[i]:g}) lies outside its bounds ({low:g}, {high:g})"
            )
        lower[i], upper[i] = low, high
    return lower, upper


def calibrate(
    params: TransportParameters,
    frame: SiteFrame,
    x: ArrayLike,
    y: ArrayLike,
    t: ArrayLike,
    observed: ArrayLike,
    z: ArrayLike = 0.0,
    fit: Sequence[str] = FITTABLE,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    floor: float = DEFAULT_FLOOR,
    confidence: float = 0.95,
) -> CalibrationResult:
    """Calibrate transport parameters to observed concentrations.

    Parameters
    ----------
    params : TransportParameters
        Starting parameter set; parameters not listed in ``fit`` stay fixed.
    frame : SiteFrame
        Source location and flow direction.
    x, y : array_like
        Observation locations in site coordinates [m].
    t : array_like
        Observation times [days since source activation]; a scalar or one
        value per observation (several rounds can be fitted jointly).
    observed : array_like
        Observed concentrations [mg/L], >= 0.
    z : array_like, optional
        Vertical offset of the samples from the source centre [m].
    fit : sequence of str
        Names of the parameters to estimate, a subset of :data:`FITTABLE`.
    bounds : mapping, optional
        ``{name: (lower, upper)}`` in parameter units.  Defaults to the
        starting value divided / multiplied by 100.
    floor : float
        Positive floor concentration [mg/L] used inside the logarithms.
    confidence : float
        Confidence level for the intervals, in (0, 1).

    Returns
    -------
    CalibrationResult
        See the module docstring for the objective function and the
        confidence-interval formula.
    """
    names = tuple(fit)
    if not names:
        raise ValueError("at least one parameter must be selected for fitting")
    if len(set(names)) != len(names):
        raise ValueError("parameters to fit must not be repeated")
    invalid = [name for name in names if name not in FITTABLE]
    if invalid:
        raise ValueError(f"cannot fit {invalid}; choose from {list(FITTABLE)}")
    if not (math.isfinite(floor) and floor > 0):
        raise ValueError("floor must be a positive concentration")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    obs = np.asarray(observed, dtype=float)
    if obs.ndim != 1:
        raise ValueError("observed must be 1-D")
    try:
        xo, yo, zo, to = (
            np.broadcast_to(np.asarray(a, dtype=float), obs.shape) for a in (x, y, z, t)
        )
    except ValueError as exc:
        raise ValueError("x, y, z and t must be scalars or match the length of observed") from exc
    if not np.all(np.isfinite(obs)) or np.any(obs < 0):
        raise ValueError("observed concentrations must be finite and non-negative")
    n_above = int(np.sum(obs > floor))
    if n_above < len(names):
        raise ValueError(
            f"only {n_above} observation(s) above the floor of {floor:g} mg/L; "
            f"at least {len(names)} are needed to fit {len(names)} parameter(s)"
        )

    start = np.array([getattr(params, name) for name in names])
    if np.any(start <= 0):
        zero = [name for name, value in zip(names, start) if value <= 0]
        raise ValueError(
            f"parameter(s) {zero} are zero in the current state; set a positive "
            "starting value before fitting (the search is done in log space)"
        )
    lower, upper = _resolve_bounds(names, start, bounds)
    ln_obs = np.log(np.maximum(obs, floor))

    def with_theta(theta: np.ndarray) -> TransportParameters:
        return params.with_values(**dict(zip(names, np.exp(theta).tolist())))

    def residuals(theta: np.ndarray) -> np.ndarray:
        model = concentration_at_site_points(xo, yo, to, with_theta(theta), frame, z=zo)
        return ln_obs - np.log(np.maximum(model, floor))

    theta0 = np.log(start)
    before = residuals(theta0)
    solution = least_squares(
        residuals, theta0, bounds=(np.log(lower), np.log(upper)), method="trf", jac="3-point"
    )
    theta = np.clip(solution.x, np.log(lower), np.log(upper))
    after = solution.fun
    n, k = obs.size, len(names)

    intervals: dict[str, tuple[float, float] | None] = {name: None for name in names}
    free = np.flatnonzero(solution.active_mask == 0)
    jacobian = solution.jac[:, free]
    dof = n - free.size
    if free.size > 0 and dof > 0 and np.linalg.matrix_rank(jacobian) == free.size:
        covariance = float(np.sum(after**2)) / dof * np.linalg.inv(jacobian.T @ jacobian)
        half_width = stats.t.ppf(0.5 + 0.5 * confidence, dof) * np.sqrt(np.diag(covariance))
        for column, i in enumerate(free):
            intervals[names[i]] = (
                float(math.exp(theta[i] - half_width[column])),
                float(math.exp(theta[i] + half_width[column])),
            )

    fitted = {name: float(math.exp(value)) for name, value in zip(names, theta)}
    return CalibrationResult(
        params=params.with_values(**fitted),
        fitted=fitted,
        ci=intervals,
        at_bound={name: bool(flag != 0) for name, flag in zip(names, solution.active_mask)},
        confidence=float(confidence),
        rmse_ln_before=float(np.sqrt(np.mean(before**2))),
        rmse_ln_after=float(np.sqrt(np.mean(after**2))),
        n_observations=int(n),
        n_above_floor=n_above,
        floor=float(floor),
        success=bool(solution.success),
        message=str(solution.message),
    )


def assimilate(
    state: TwinState,
    rounds: Sequence[MonitoringRound],
    fit: Sequence[str] = FITTABLE,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    floor: float = DEFAULT_FLOOR,
    confidence: float = 0.95,
    label: str | None = None,
) -> tuple[TwinState, CalibrationResult]:
    """Update a twin state with one or more monitoring rounds.

    All supplied rounds are fitted jointly, starting from the parameters in
    ``state``.  The input state is not modified.

    Parameters
    ----------
    state : TwinState
        Current twin state.
    rounds : sequence of MonitoringRound
        Monitoring data; pass the new round alone, or together with earlier
        rounds to calibrate against the cumulative record.
    fit, bounds, floor, confidence
        See :func:`calibrate`.
    label : str, optional
        Label stored in the history record; defaults to the round labels.

    Returns
    -------
    new_state : TwinState
        State with updated parameters and one more history record.
    result : CalibrationResult
    """
    if not rounds:
        raise ValueError("at least one monitoring round is required")
    xs, ys, zs, ts, cs = [], [], [], [], []
    for item in rounds:
        if not (math.isfinite(item.time) and item.time > 0):
            raise ValueError("monitoring round time must be a positive number of days")
        wells = validate_wells(item.wells)
        xs.append(wells["x"].to_numpy())
        ys.append(wells["y"].to_numpy())
        zs.append(wells["z"].to_numpy() if "z" in wells.columns else np.zeros(len(wells)))
        ts.append(np.full(len(wells), float(item.time)))
        cs.append(wells["concentration"].to_numpy())
    result = calibrate(
        state.params,
        state.frame,
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(ts),
        np.concatenate(cs),
        z=np.concatenate(zs),
        fit=fit,
        bounds=bounds,
        floor=floor,
        confidence=confidence,
    )
    record = {
        "label": label if label is not None else "; ".join(item.label for item in rounds if item.label),
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "round_times_days": [float(item.time) for item in rounds],
        **result.to_dict(),
        "parameters_after": result.params.to_dict(),
    }
    new_state = TwinState(
        site_name=state.site_name,
        frame=state.frame,
        params=result.params,
        history=[*state.history, record],
    )
    return new_state, result


def forecast(
    state: TwinState,
    times: Sequence[float],
    threshold: float,
    x: ArrayLike,
    y: ArrayLike,
    z: float = 0.0,
    porosity: float | None = None,
    thickness: float | None = None,
) -> list[tuple[float, PlumeDelineation]]:
    """Project the plume extent at future times with the current twin state.

    For every time the transport model is evaluated on the grid ``(x, y)``
    and delineated at ``threshold``.  The projection assumes the current
    parameters, a constant source and steady uniform flow remain valid.

    Parameters
    ----------
    state : TwinState
        Twin state supplying parameters, source location and flow direction.
    times : sequence of float
        Times [days since source activation], each > 0.
    threshold : float
        User-supplied concentration threshold [mg/L].
    x, y : array_like
        1-D node coordinates of the evaluation grid, site coordinates [m].
    z : float, optional
        Vertical offset of the horizontal slice from the source centre [m].
    porosity, thickness : float, optional
        Passed to :func:`plumetwin.delineate.delineate` for the mass estimate.

    Returns
    -------
    list of (time, PlumeDelineation)
        In the order of ``times``.
    """
    if len(times) == 0:
        raise ValueError("at least one forecast time is required")
    steps = []
    for time in times:
        if not (math.isfinite(time) and time > 0):
            raise ValueError("forecast times must be positive numbers of days")
        grid = concentration_grid(state.params, state.frame, float(time), x, y, z=z)
        plume = delineate(
            grid,
            threshold,
            flow_direction_deg=state.frame.flow_direction_deg,
            porosity=porosity,
            thickness=thickness,
        )
        steps.append((float(time), plume))
    return steps
