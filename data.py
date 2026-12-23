"""Seeded operational panel. A forecast for month t uses data through t-1."""
import numpy as np
import pandas as pd

SEED = 731
FEATURES = {
    "incidents": "Prior month incidents",
    "overdue": "Overdue actions",
    "exceptions": "Open exceptions",
    "changes": "Recent system changes",
    "coverage": "Test coverage (%)",
    "incident_sum": "Incidents over 3 months",
    "prior_failures": "Failures over 6 months",
    "delta": "Change in overdue actions",
}
DOMAINS = ["Payments", "Access", "Vendor oversight", "Reconciliation", "Continuity"]


def simulate(seed=SEED):
    rng = np.random.default_rng(seed)
    n = 100
    risk = rng.normal(0, 0.8, n)
    pressure = risk.copy()
    frames = []
    for month in pd.period_range("2022-01", "2025-12", freq="M"):
        pressure = 0.6 * pressure + 0.4 * risk + rng.normal(0, 0.65, n)
        shifted = month >= pd.Period("2025-09")
        overdue = rng.poisson(np.clip(1.6 + pressure + shifted, .1, 9))
        incidents = rng.poisson(np.clip(.6 + .42 * pressure, .02, 5))
        exceptions = rng.poisson(np.clip(1 + .8 * pressure, .05, 8))
        changes = rng.poisson(5 + 3 * shifted, n)
        coverage = np.clip(np.rint(93 - 4 * pressure - 4 * shifted + rng.normal(0, 5, n)), 50, 100)
        logit = (-3.45 + .23 * overdue + .24 * incidents + .15 * exceptions
                 + .035 * (95 - coverage) + .45 * pressure + .8 * ((changes >= 8) & (coverage < 90)))
        future = rng.binomial(1, 1 / (1 + np.exp(-logit)))
        # Only the previous month's draw is observed at this cutoff.
        frames.append(pd.DataFrame(dict(
            month=str(month), control=[f"C{i:03d}" for i in range(1,n+1)],
            domain=[DOMAINS[i % len(DOMAINS)] for i in range(n)], incidents=incidents,
            overdue=overdue, exceptions=exceptions, changes=changes, coverage=coverage,
            failed=previous if frames else rng.binomial(1,.08,n))))
        previous = future
    return pd.concat(frames,ignore_index=True)


def engineer(raw):
    frame = raw.sort_values(["control","month"]).copy()
    if frame.duplicated(["control","month"]).any() or frame.isna().any().any():
        raise ValueError("Duplicate or missing input")
    if not frame.failed.isin([0,1]).all() or not frame.coverage.between(0,100).all():
        raise ValueError("Invalid target or coverage")
    cols = ["incidents","overdue","exceptions","changes"]
    if not np.isfinite(frame[cols]).all().all() or (frame[cols]<0).any().any():
        raise ValueError("Counts must be finite and nonnegative")
    frame["period"] = pd.PeriodIndex(frame.month,freq="M")
    grouped = frame.groupby("control")
    steps = frame.period.astype(int).groupby(frame.control).diff().dropna()
    if not steps.eq(1).all():
        raise ValueError("Nonconsecutive control history")
    frame["incident_sum"] = grouped.incidents.transform(lambda x:x.rolling(3).sum())
    frame["prior_failures"] = grouped.failed.transform(lambda x:x.rolling(6).sum())
    frame["delta"] = grouped.overdue.diff()
    frame["target"] = grouped.failed.shift(-1)
    frame["forecast"] = (frame.period+1).astype(str)
    return frame.dropna(subset=list(FEATURES)).reset_index(drop=True)
