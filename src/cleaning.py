"""Step 3 of the flow: fix missing values and impossible readings."""
import numpy as np
import pandas as pd

VALID = {  # physically possible ranges; anything outside is a sensor error
    "ph": (0, 14), "temperature": (0, 50), "do": (0, 20),
    "ammonia": (0, 10), "turbidity": (0, 3000),
}


def clean(df):
    """Return (clean_df, report). Impossible values -> NaN -> time-interpolated."""
    df = df.copy().sort_values("ts").reset_index(drop=True)
    report = {"impossible": 0, "missing_filled": 0}
    for col, (lo, hi) in VALID.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = (df[col] < lo) | (df[col] > hi)
        report["impossible"] += int(bad.sum())
        df.loc[bad, col] = np.nan
    gaps = int(df[list(VALID)].isna().sum().sum())
    df[list(VALID)] = (df.set_index("ts")[list(VALID)]
                       .interpolate(method="time", limit_direction="both").values)
    report["missing_filled"] = gaps
    return df, report
