# plumetwin

A lightweight "digital twin" toolkit for environmental site assessment and
plume delineation at petroleum hydrocarbon spill sites. It couples an
analytical dissolved-phase transport model (Domenico, 1987) with
monitoring-well data: the model is re-calibrated whenever a new monitoring
round arrives, and the calibrated state is used to map and forecast the plume.

plumetwin is a simplified screening and research tool written in pure Python
(numpy, scipy, pandas, contourpy). Please read the [Limitations](#limitations)
before using it.

Conventions used everywhere: coordinates are **local site coordinates in
metres** (an arbitrary Cartesian site grid, not longitude/latitude), time is
in **days** since the source became active, concentrations are in **mg/L**.

## Tools

Every tool is available as a Python function and as a command-line
subcommand (`python -m plumetwin.cli <tool> ...`, or `plumetwin <tool> ...`
after installation). Each subcommand prints a JSON summary to standard output.

| Tool | Module | Purpose |
| --- | --- | --- |
| `transport` | `plumetwin/transport.py` | Domenico (1987) 3-D analytical solution with advection, dispersion, linear retardation and first-order decay; evaluation at points or on a grid |
| `interpolate` | `plumetwin/interpolate.py` | Inverse-distance weighting and ordinary kriging of well concentrations onto a grid, with leave-one-out cross-validation |
| `delineate` | `plumetwin/delineate.py` | Plume area, along-flow length, centre of mass and dissolved mass above a user-supplied threshold; boundary export as GeoJSON |
| `assimilate` | `plumetwin/assimilate.py` | Calibration of the twin state to monitoring rounds (bounded nonlinear least squares on log-concentrations) and forecast of plume extent |

A helper subcommand `init` writes a new twin state file, and
`plumetwin/sitedata.py` holds the shared grid container and CSV readers.

### File formats

* Wells CSV: columns `well_id, x, y, concentration` (optional `z` = sample
  depth relative to the source centre, in metres).
* Grid CSV: long format, columns `x, y, concentration`, one row per node of a
  regular grid. Empty value cells mean "no estimate".
* Twin state JSON: site frame (source location, flow direction measured in
  degrees counter-clockwise from the site +x axis), transport parameters and
  the history of updates.
* GeoJSON: `FeatureCollection` with `Polygon` / `MultiPolygon` features. The
  coordinates are the local site coordinates in metres. This departs from
  RFC 7946, which assumes WGS 84 longitude/latitude; tell your GIS software
  which coordinate system the site grid uses, or transform the coordinates.

### Examples

All commands below were run from the repository root on the synthetic sample
data in `examples/`, writing to a scratch folder `out/`. The output shown is
copied from those runs (long JSON output is abbreviated with `...`). The grid
used throughout is 131 x 101 nodes at 2 m spacing. The threshold of
0.005 mg/L, the porosity of 0.3 and the thickness of 3 m are illustrative
inputs for the synthetic site; choose values that apply to your site,
compound and jurisdiction.

**transport** - evaluate the model of a twin state on a grid:

```
python -m plumetwin.cli transport --state examples/twin_state_initial.json --time 1460 --xmin 0 --xmax 260 --ymin 0 --ymax 200 --nx 131 --ny 101 --out out/model_grid.csv
```

```
{
  "tool": "transport",
  "time_days": 1460.0,
  "z_m": 0.0,
  "out": "out/model_grid.csv",
  "nx": 131,
  "ny": 101,
  "max_concentration_mg_per_L": 5.956139357453324,
  "min_concentration_mg_per_L": 0.0
}
```

Use `--points wells.csv` instead of the grid options to evaluate the model at
listed locations.

**interpolate** - ordinary kriging of ln(concentration), restricted to the
convex hull of the wells, with leave-one-out cross-validation:

```
python -m plumetwin.cli interpolate --wells examples/wells_round3.csv --method ok --log --clip-hull --xmin 0 --xmax 260 --ymin 0 --ymax 200 --nx 131 --ny 101 --out out/kriging_grid.csv --cv-out out/kriging_loo.csv
```

```
{
  "tool": "interpolate",
  "method": "ok",
  "log_transform": true,
  "n_wells": 20,
  ...
  "variogram": {
    "model": "spherical",
    "nugget": 7.081865755743803e-21,
    "psill": 9.191860741652876,
    "range": 49.78997899129347
  },
  "leave_one_out": {
    "n": 20,
    "rmse_mg_per_L": 4.34928548454693,
    "me_mg_per_L": -0.9630338172740848
  },
  ...
}
```

With `--method idw --power 2` on the same wells the leave-one-out RMSE was
4.268 mg/L and the mean error 0.310 mg/L. In both cases the error is
dominated by the well next to the source, whose concentration is far higher
than that of any neighbour.

**delineate** - plume above a threshold on a grid, with GeoJSON export:

```
python -m plumetwin.cli delineate --grid out/kriging_grid.csv --threshold 0.005 --flow-direction-deg 20 --porosity 0.3 --thickness 3 --geojson out/plume.geojson
```

```
{
  "tool": "delineate",
  "grid": "out/kriging_grid.csv",
  "threshold_mg_per_L": 0.005,
  "flow_direction_deg": 20.0,
  "area_m2": 5315.727779743123,
  "length_m": 146.3121833221318,
  "centroid_x_m": 60.08136176439727,
  "centroid_y_m": 66.89631866387484,
  "max_concentration_mg_per_L": 14.334166063116731,
  "dissolved_mass_kg": 2.7223088378611897,
  "n_parts": 1,
  "touches_grid_edge": true,
  "geojson": "out/plume.geojson"
}
```

`touches_grid_edge: true` reports that the plume reaches the limit of the
gridded values (here the convex hull of the wells), so it is not closed by
the data there and the figures are lower bounds.

**assimilate** - calibrate the twin state to monitoring rounds (here all
three synthetic rounds jointly) and write the updated state:

```
python -m plumetwin.cli assimilate --state examples/twin_state_initial.json --wells examples/wells_round1.csv examples/wells_round2.csv examples/wells_round3.csv --time 365 730 1460 --label "rounds 1-3" --out-state out/twin_state.json
```

```
{
  "tool": "assimilate",
  "state_in": "examples/twin_state_initial.json",
  "state_out": "out/twin_state.json",
  "fitted_parameters": {
    "source_concentration": {
      "value": 13.567201478051956,
      "ci_low": 12.25773322965974,
      "ci_high": 15.016557506788287,
      "at_bound": false
    },
    "velocity": {
      "value": 0.07886684841353843,
      "ci_low": 0.07621618461265385,
      "ci_high": 0.08160969760288121,
      "at_bound": false
    },
    "decay_rate": {
      "value": 0.002207649136526572,
      "ci_low": 0.001984401431921004,
      "ci_high": 0.002456012494048903,
      "at_bound": false
    }
  },
  "confidence_level": 0.95,
  "rmse_ln_before": 1.2434109326334943,
  "rmse_ln_after": 0.18325394895610106,
  "n_observations": 60,
  "n_above_floor": 42,
  ...
}
```

The synthetic data were generated with source concentration 12 mg/L,
velocity 0.08 m/day and decay rate 0.002 1/day
(`examples/synthetic_truth.json`); the starting state had 6, 0.05 and 0.001.
Note that the approximate 95 % interval for the source concentration does not
contain the generating value in this run, a reminder that the intervals are
linearised approximations (see Model background). Fitting all three
parameters to round 1 alone drove the decay rate to its lower bound
(reported with `"at_bound": true` and no interval): an early round in which
few wells are above the floor does not constrain decay.

**assimilate (forecast option)** - project the plume extent with the current
state:

```
python -m plumetwin.cli assimilate --state out/twin_state.json --forecast-times 2190 3650 --threshold 0.005 --porosity 0.3 --thickness 3 --xmin 0 --xmax 260 --ymin 0 --ymax 200 --nx 131 --ny 101 --forecast-geojson out/forecast.geojson
```

```
{
  "tool": "assimilate",
  "state_in": "out/twin_state.json",
  "forecast": [
    {
      "time_days": 2190.0,
      "threshold_mg_per_L": 0.005,
      "flow_direction_deg": 20.0,
      "area_m2": 7840.142889988933,
      "length_m": 156.13553866428626,
      ...
      "dissolved_mass_kg": 3.114153975747124,
      "n_parts": 1,
      "touches_grid_edge": false
    },
    {
      "time_days": 3650.0,
      ...
      "area_m2": 8236.086545447497,
      "length_m": 165.16527783011873,
      ...
    }
  ],
  "forecast_geojson": "out/forecast.geojson"
}
```

`--wells/--time/--out-state` and `--forecast-times` can be combined in one
call; the forecast then uses the freshly updated state.

**init** - create a twin state from scratch:

```
python -m plumetwin.cli init --out out/my_state.json --site-name "My site" --source-x 40 --source-y 60 --flow-direction-deg 20 --source-concentration 6 --velocity 0.05 --alpha-x 8 --alpha-y 0.8 --alpha-z 0.05 --source-width 12 --source-thickness 3 --retardation 1.5 --decay-rate 0.001
```

### Python API

```python
from plumetwin import (MonitoringRound, assimilate, concentration_grid, delineate,
                       load_state, read_wells_csv, regular_axes, to_geojson, write_geojson)

state = load_state("examples/twin_state_initial.json")
rounds = [MonitoringRound(read_wells_csv(f"examples/wells_round{i}.csv"), t)
          for i, t in ((1, 365.0), (2, 730.0), (3, 1460.0))]
state, result = assimilate(state, rounds)

x, y = regular_axes(0, 260, 0, 200, 131, 101)
grid = concentration_grid(state.params, state.frame, 1460.0, x, y)
plume = delineate(grid, threshold=0.005, flow_direction_deg=state.frame.flow_direction_deg,
                  porosity=0.3, thickness=3.0)
write_geojson("plume.geojson", to_geojson(plume))
```

### Sample data and demo

Everything in `examples/` is **synthetic**. `examples/generate_sample_data.py`
(fixed random seed) defines a fictitious site with 20 monitoring wells,
evaluates the transport model for three monitoring rounds (365, 730 and
1460 days) and multiplies the result by lognormal noise (sigma = 0.25 in ln
units); values below a synthetic reporting limit of 0.001 mg/L are set to
that limit. No field measurements are included.

`python examples/run_demo.py` exercises every tool through the Python API and
writes its outputs to `demo_output/`. Its console output from an actual run:

```
1. assimilate (synthetic rounds; each update uses all rounds so far)
  update 1: rmse_ln 1.243 -> 0.123
    source_concentration = 10.13 (95% CI 8.915 to 11.5)
    velocity = 0.07988 (95% CI 0.07714 to 0.08273)
  update 2: rmse_ln 0.233 -> 0.154
    source_concentration = 11.96 (95% CI 10.51 to 13.61)
    velocity = 0.0771 (95% CI 0.07368 to 0.08067)
    decay_rate = 0.001654 (95% CI 0.001171 to 0.002337)
  update 3: rmse_ln 0.232 -> 0.183
    source_concentration = 13.57 (95% CI 12.26 to 15.02)
    velocity = 0.07887 (95% CI 0.07622 to 0.08161)
    decay_rate = 0.002208 (95% CI 0.001984 to 0.002456)
2. transport (calibrated model, t = 1460 d)
  grid 131 x 101, max concentration 13.562 mg/L
3. interpolate (round 3 wells)
  IDW (power 2): LOO RMSE 4.268 mg/L, ME 0.310 mg/L
  OK of ln(C): spherical variogram, nugget 7.08e-21, partial sill 9.19, range 49.8 m
  OK of ln(C): LOO RMSE 4.349 mg/L, ME -0.963 mg/L
4. delineate (threshold 0.005 mg/L, illustrative)
  model  : area 6770 m2, length 136.3 m, dissolved mass 3.06 kg, parts 1, truncated False
  kriging: area 5316 m2, length 146.3 m, dissolved mass 2.72 kg, parts 1, truncated True
5. forecast (current twin state)
  t =   1460 d: area 6770 m2, length 136.3 m, dissolved mass 3.06 kg, parts 1, truncated False
  t =   2190 d: area 7840 m2, length 156.1 m, dissolved mass 3.11 kg, parts 1, truncated False
  t =   3650 d: area 8236 m2, length 165.2 m, dissolved mass 3.12 kg, parts 1, truncated False
  t =   7300 d: area 8244 m2, length 165.4 m, dissolved mass 3.12 kg, parts 1, truncated False
```

These numbers describe the synthetic example only. Because the data were
generated with the same model that is being calibrated, they say nothing
about how well the approach performs at a real site.

## Install

Requires Python 3.10 or newer with numpy, scipy, pandas and contourpy
(contourpy is the contouring library that matplotlib uses and is installed
together with matplotlib). It has so far been run only on Python 3.12 with
numpy 2.x, scipy 1.x, pandas 3.x and contourpy 1.4; the lower version bounds
in `pyproject.toml` are untested.

```
pip install -e .
```

This installs the `plumetwin` command together with `plumetwin-transport`,
`plumetwin-interpolate`, `plumetwin-delineate` and `plumetwin-assimilate`.
Without installing, run the tools from the repository root with
`python -m plumetwin.cli`.

Run the tests (standard-library `unittest`, no extra packages):

```
python -m unittest discover -s tests -v
```

## Model background

### Transport (Domenico, 1987)

A vertical planar source of width `Y` and thickness `Z` at `x = 0`, centred
on `y = 0, z = 0`, holds a constant concentration `C0` from `t = 0`.
Groundwater flows uniformly along `+x` with seepage velocity `vs`. With
retardation factor `R`, first-order decay rate `lam` and dispersivities
`ax, ay, az`:

```
C(x, y, z, t) = (C0 / 8)
    * exp{ x / (2 ax) * [1 - sqrt(1 + 4 lam ax / v)] }
    * erfc{ [x - v t sqrt(1 + 4 lam ax / v)] / [2 sqrt(ax v t)] }
    * { erf[(y + Y/2) / (2 sqrt(ay x))] - erf[(y - Y/2) / (2 sqrt(ay x))] }
    * { erf[(z + Z/2) / (2 sqrt(az x))] - erf[(z - Z/2) / (2 sqrt(az x))] }

v = vs / R
```

Using `v = vs / R` with an unscaled `lam` applies the decay rate to the
dissolved and sorbed phases alike, as in BIOSCREEN-type screening models
(Newell et al., 1996). The solution is defined for `x >= 0`; the code returns
zero upgradient of the source plane. A source of thickness `b` at the water
table that spreads only downwards can be represented by `Z = 2 b` with `z`
measured down from the water table. Site coordinates are mapped to model
coordinates by a translation to the source centre and a rotation by the flow
direction.

**Approximation error.** The Domenico solution is approximate. It keeps only
the first term of the one-dimensional Ogata-Banks solution and replaces time
by `x / v` in the transverse spreading terms; it is exact only for zero
longitudinal dispersivity. Published comparisons with the exact solution for
a patch source (Wexler, 1992) report small errors on the plume centreline for
advection-dominated conditions behind the advective front, and errors that
grow with longitudinal dispersivity, off the centreline and near or beyond
the advective front, where concentrations are typically under-predicted and
the error can be large (Guyonnet and Neville, 2004; Srinivasan et al., 2007;
West et al., 2007). plumetwin does not correct for this.

### Interpolation

Inverse-distance weighting: `z*(s0) = sum_i w_i z_i / sum_i w_i` with
`w_i = d(s0, s_i)^-p`.

Ordinary kriging: `z*(s0) = sum_i w_i z_i`, where the weights solve

```
[ Gamma  1 ] [ w  ]   [ gamma0 ]
[ 1^T    0 ] [ mu ] = [   1    ]        sigma_ok^2 = w^T gamma0 + mu
```

with `Gamma_ij = gamma(|s_i - s_j|)` and `gamma0_i = gamma(|s_i - s0|)`, so
that the weights sum to one. The semivariogram (nugget `c0`, partial sill
`c`, range `a`, `gamma(0) = 0`) is either

```
spherical:    gamma(h) = c0 + c [1.5 h/a - 0.5 (h/a)^3]  for 0 < h < a,  c0 + c  for h >= a
exponential:  gamma(h) = c0 + c [1 - exp(-3 h / a)]
```

and is fitted by bounded least squares to the isotropic empirical
semivariogram `gamma(h_k) = 1/(2 N_k) sum (z_i - z_j)^2`, weighting each lag
bin by the square root of its pair count. All wells are used for every
prediction (global neighbourhood). With the log option, kriging is done on
`ln(C)` and back-transformed with `exp` without a lognormal bias correction,
so the map estimates the local median rather than the mean. Leave-one-out
cross-validation reports `RMSE = sqrt(mean(e^2))` and `ME = mean(e)` with
`e = predicted - observed` in mg/L; the variogram is fitted once to all wells
and not refitted for each left-out well.

Away from the wells both interpolators drift towards an average of the data.
That is not evidence of contamination, so the `--clip-hull` option
(`clip_to_hull=True`) leaves nodes outside the convex hull of the wells empty.

### Delineation

The plume is the set of grid locations at or above the user-supplied
threshold. The boundary is traced with contourpy using linear interpolation
between nodes.

* Area: enclosed area of the boundary polygons (outer rings minus holes).
* Length: for each plume part, `max(s) - min(s)` of
  `s = x cos(theta) + y sin(theta)` over its boundary, where `theta` is the
  flow direction; the largest part length is reported.
* Centre of mass: concentration-weighted mean position of the plume nodes.
* Dissolved mass: `M = n * b * sum(w_ij * C_ij) / 1000` in kg, with porosity
  `n`, saturated plume thickness `b` (m), node areas `w_ij` (m2) and `C` in
  mg/L (= g/m3). The concentration is assumed uniform over `b`; sorbed and
  non-aqueous-phase (NAPL) mass are not included.

No regulatory threshold is built in.

### Assimilation

Selected parameters `p` (source concentration, seepage velocity, decay rate)
are estimated with `scipy.optimize.least_squares` (trust-region reflective,
bounded) in `theta = ln(p)`:

```
r_i(theta) = ln(max(C_obs_i, floor)) - ln(max(C_model_i(theta), floor))
minimise sum_i r_i^2   subject to   ln(lower) <= theta <= ln(upper)
```

`floor` (default 0.001 mg/L, option `--floor`) keeps non-detects and
vanishing model values finite; set it to the reporting limit of your data.
Default bounds are the starting value divided and multiplied by 100
(option `--bounds NAME:LOWER:UPPER`). Approximate confidence intervals use
the Jacobian `J` at the optimum:

```
s^2 = sum(r_i^2) / (n - k),   Cov(theta) = s^2 (J^T J)^-1,
CI = exp(theta +/- t(n - k) * sqrt(diag Cov))
```

They assume independent log-normal errors and a locally linear model, and
ignore uncertainty in the parameters that are held fixed (dispersivities,
source geometry, retardation, flow direction, source position) and in the
model structure, so they are usually too narrow. The reported misfit is
`rmse_ln = sqrt(mean(r_i^2))` before and after the update. Each update is
appended to the `history` list of the twin state file. Several rounds can be
fitted jointly; velocity and decay rate are hard to separate from a single
round, especially once the plume is close to steady state.

The forecast evaluates the transport model at the requested times with the
current parameters and delineates the result; it assumes a constant source
and unchanged flow conditions.

## Limitations

plumetwin is a simplified screening and research tool. It is **not** a
substitute for a site-specific numerical groundwater flow and transport model
or for a regulatory site assessment, and its results should not be used on
their own for compliance, risk or remediation decisions.

* The software has not been validated against field data or against other
  codes. The automated tests check internal consistency and mathematical
  properties only, and the sample data are synthetic.
* The transport model assumes a homogeneous, isotropic aquifer, steady
  uniform one-directional flow, a constant-concentration planar source, a
  single dissolved compound, linear equilibrium sorption and first-order
  decay. It does not represent heterogeneity, changing flow directions,
  water-table fluctuation, source depletion, NAPL dissolution kinetics,
  electron-acceptor-limited biodegradation, volatilisation or pumping.
* The Domenico solution is itself an approximation (see Model background).
* Source position, source geometry, flow direction, dispersivities and
  retardation are user inputs that the calibration does not adjust.
* Calibration can be non-unique; confidence intervals are linearised
  approximations.
* Interpolated maps depend strongly on well layout, on the variogram model
  and on the log transform. A global isotropic variogram is a crude
  description of an elongated plume, and with roughly 20 wells the empirical
  variogram is poorly constrained.
* The dissolved-mass estimate assumes a vertically uniform concentration
  over the stated thickness and excludes sorbed and NAPL mass.
* Thresholds, porosity and thickness are user inputs; the values in the
  examples are illustrative only.
* GeoJSON output is in local site metres, not WGS 84.

## Related publication

A. Anokye, M. R. Islam (2024). "GIS-Integrated Digital Twin Framework for
Dynamic Environmental Site Assessment and Contaminated Plume Delineation in
Petroleum Hydrocarbon Spill Zones." *American Journal of Data Science and
Analytics* 5(12), 01-42.

This software is an independent open implementation of the general approach
(an analytical transport model kept in step with monitoring data and mapped
spatially). It is not the code or the data used in the paper, and it does not
reproduce the paper's results.

## References

* Domenico, P.A. (1987). An analytical model for multidimensional transport
  of a decaying contaminant species. Journal of Hydrology 91, 49-58.
* Guyonnet, D., Neville, C. (2004). Dimensionless analysis of two analytical
  solutions for 3-D solute transport in groundwater. Journal of Contaminant
  Hydrology 75, 141-153.
* Newell, C.J., McLeod, R.K., Gonzales, J.R. (1996). BIOSCREEN Natural
  Attenuation Decision Support System, User's Manual. EPA/600/R-96/087.
* Srinivasan, V., Clement, T.P., Lee, K.K. (2007). Domenico solution - is it
  valid? Ground Water 45, 136-146.
* West, M.R., Kueper, B.H., Ungs, M.J. (2007). On the use and error of
  approximation in the Domenico (1987) solution. Ground Water 45, 126-135.
* Wexler, E.J. (1992). Analytical solutions for one-, two-, and
  three-dimensional solute transport in ground-water systems with uniform
  flow. USGS Techniques of Water-Resources Investigations, Book 3, Chapter B7.

## License

MIT License. Copyright (c) 2026 Md. Rashedul Islam. See `LICENSE`.
