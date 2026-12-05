"""Generate the SYNTHETIC sample data set shipped in this directory.

Nothing here is measured field data.  A fictitious site is defined, the
Domenico transport model in :mod:`plumetwin.transport` is evaluated at 20
fictitious monitoring wells for three monitoring rounds, and multiplicative
lognormal noise is applied.  The random seed is fixed, so re-running the
script reproduces the files exactly:

    wells_round1.csv, wells_round2.csv, wells_round3.csv
        columns well_id, x, y, concentration (local site metres, mg/L)
    twin_state_initial.json
        a deliberately imperfect starting twin state (prior guess)
    synthetic_truth.json
        the parameters used to generate the data, for comparison

Usage (from the repository root)::

    python examples/generate_sample_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from plumetwin.assimilate import TwinState  # noqa: E402
from plumetwin.transport import (  # noqa: E402
    SiteFrame,
    TransportParameters,
    concentration_at_site_points,
)

SEED = 20240612
SITE_NAME = "Synthetic demonstration site (not real data)"
ROUND_TIMES_DAYS = (365.0, 730.0, 1460.0)
NOISE_SIGMA_LN = 0.25
REPORTING_LIMIT = 0.001  # mg/L, synthetic

FRAME = SiteFrame(source_x=40.0, source_y=60.0, flow_direction_deg=20.0)

TRUE_PARAMS = TransportParameters(
    source_concentration=12.0,  # mg/L
    velocity=0.08,  # m/day
    alpha_x=8.0,  # m
    alpha_y=0.8,  # m
    alpha_z=0.05,  # m
    source_width=12.0,  # m
    source_thickness=3.0,  # m
    retardation=1.5,
    decay_rate=0.002,  # 1/day
)

PRIOR_PARAMS = TRUE_PARAMS.with_values(source_concentration=6.0, velocity=0.05, decay_rate=0.001)

# Nominal well positions as (distance downgradient, transverse offset) in metres.
WELL_LAYOUT = (
    (-15.0, 0.0), (3.0, 0.0), (15.0, 0.0), (30.0, 0.0), (45.0, 0.0),
    (60.0, 0.0), (80.0, 0.0), (100.0, 0.0), (125.0, 0.0), (155.0, 0.0),
    (15.0, 8.0), (15.0, -8.0), (40.0, 10.0), (40.0, -12.0), (70.0, 14.0),
    (70.0, -15.0), (100.0, 18.0), (110.0, -20.0), (30.0, 30.0), (60.0, -35.0),
)


def build_wells(rng: np.random.Generator) -> pd.DataFrame:
    """Return the well table (id and site coordinates rounded to 0.1 m)."""
    layout = np.array(WELL_LAYOUT) + rng.uniform(-2.0, 2.0, size=(len(WELL_LAYOUT), 2))
    x, y = FRAME.to_site(layout[:, 0], layout[:, 1])
    return pd.DataFrame(
        {
            "well_id": [f"MW-{i + 1:02d}" for i in range(len(WELL_LAYOUT))],
            "x": np.round(x, 1),
            "y": np.round(y, 1),
        }
    )


def main() -> None:
    """Write the synthetic CSV and JSON files next to this script."""
    rng = np.random.default_rng(SEED)
    wells = build_wells(rng)
    for number, time in enumerate(ROUND_TIMES_DAYS, start=1):
        clean = concentration_at_site_points(wells["x"], wells["y"], time, TRUE_PARAMS, FRAME)
        noisy = clean * rng.lognormal(mean=0.0, sigma=NOISE_SIGMA_LN, size=len(wells))
        table = wells.copy()
        table["concentration"] = np.round(np.maximum(noisy, REPORTING_LIMIT), 4)
        table.to_csv(HERE / f"wells_round{number}.csv", index=False)

    TwinState(site_name=SITE_NAME, frame=FRAME, params=PRIOR_PARAMS).save(
        HERE / "twin_state_initial.json"
    )
    truth = {
        "note": "Parameters used to generate the SYNTHETIC sample data; not field data.",
        "seed": SEED,
        "round_times_days": list(ROUND_TIMES_DAYS),
        "noise_sigma_ln": NOISE_SIGMA_LN,
        "reporting_limit_mg_per_L": REPORTING_LIMIT,
        "site": FRAME.to_dict(),
        "parameters": TRUE_PARAMS.to_dict(),
    }
    with open(HERE / "synthetic_truth.json", "w", encoding="utf-8") as handle:
        json.dump(truth, handle, indent=2)
        handle.write("\n")
    print(f"wrote 3 synthetic monitoring rounds ({len(wells)} wells each) to {HERE}")


if __name__ == "__main__":
    main()
