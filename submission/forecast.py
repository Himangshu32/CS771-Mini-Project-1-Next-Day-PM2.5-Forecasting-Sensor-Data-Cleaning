"""CS771 Mini-Project 1, Part 5: next-day PM2.5 forecast for the 468 Bihar stations.

forecast(history, issue_time) -> pd.Series of PM2.5 forecasts (µg/m³) for issue_time + 24 h, indexed by sensor_id.

The fitted model and its fixed (non-learned at call time) context are loaded once from model.pkl;
station coordinates come from bihar_stations.csv in this folder. Nothing is refitted inside forecast():
the function only computes features from `history` (rows <= issue_time) and applies the stored ridge model.
The same group_features() is imported by the project notebook, so validated and submitted features are identical.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MIN_HISTORY_H = 168          # 7 days of hourly history ending at the issue time
LEAD_H = 24


def km_xy(lat, lon):
    """Approximate kilometre coordinates prescribed by the assignment."""
    return (np.asarray(lon, float) - 85.5) * 100.3, (np.asarray(lat, float) - 25.7) * 110.6


def make_context(lat, lon, region_labels):
    """Fixed spatial weights from station coordinates (no PM2.5 data involved)."""
    x, y = km_xy(lat, lon)
    D = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    n = len(x)
    off = np.where(np.eye(n, dtype=bool), np.inf, D)
    nn10 = np.zeros((n, n)); nn10[np.arange(n)[:, None], np.argsort(off, 1)[:, :10]] = 0.1

    def radius(r):                      # mean of other stations within r km (fallback: 10 nearest)
        A = ((off <= r)).astype(float)
        empty = A.sum(1) == 0
        A[empty] = nn10[empty] * 10
        return A / A.sum(1, keepdims=True)

    labels = np.asarray(region_labels)
    K = labels.max() + 1
    R = np.stack([(labels == c) / max((labels == c).sum(), 1) for c in range(K)])      # (K, n) region-mean operator
    return {"nn10": nn10, "r25": radius(25.0), "r50": radius(50.0), "region": R}


def group_features(X, i, lead, ctx, issue_time):
    """All candidate feature groups for one issue time.

    X: (hours, stations) array; row i is the issue time and only rows <= i are read.
    lead: hours from issue to target (1..24). Returns {group: (stations, k) array}.
    """
    j = i + lead                                                    # target row (never read)
    G = {}
    win = X[i - 23:i + 1][::-1]                                     # (24, n) lag 0..23
    G["lags24"] = win.T
    m24 = win.mean(0)
    dm = np.stack([X[i - 24 * k - 23:i - 24 * k + 1].mean(0) for k in range(7)], 1)   # daily means, last 7 days
    same_hour = np.stack([X[j - 24 * k] for k in range(1, 8)], 1)  # target hour on previous days (all <= i)
    G["hist7d"] = np.hstack([same_hour, dm])
    net_t, net24, net_prev = X[i].mean(), m24.mean(), dm[:, 1].mean()
    cols = []
    for Wm in (ctx["nn10"], ctx["r25"], ctx["r50"]):
        cols += [Wm @ X[i], Wm @ m24, Wm @ dm[:, 1]]
    n = X.shape[1]
    cols += [np.full(n, net_t), np.full(n, net24), np.full(n, dm.mean()), np.full(n, X[j - 24].mean())]
    G["neigh"] = np.column_stack(cols)
    G["trend"] = np.column_stack([X[i] - X[i - 24], m24 - dm[:, 1], X[i] - X[i - 3],
                                  np.full(n, net_t - X[i - 24].mean()), np.full(n, net24 - net_prev)])
    m7 = X[i - MIN_HISTORY_H + 1:i + 1].mean(0)
    rel = m7 / max(m7.mean(), 1e-6)                                # station level relative to the network (7 days)
    G["rel7d"] = np.column_stack([m7, rel, np.full(n, m7.mean())])
    regions_now = ctx["region"] @ X[i]                              # mean PM2.5 at t in each region
    G["region_abs"] = np.tile(regions_now, (n, 1))
    G["region"] = rel[:, None] * regions_now[None, :]               # regional state scaled to this station's level
    d = (issue_time.normalize() - pd.Timestamp("2024-01-01")).days
    dow = (issue_time + pd.Timedelta(hours=lead)).dayofweek
    G["calendar"] = np.tile([np.sin(2 * np.pi * d / 365), np.cos(2 * np.pi * d / 365),
                             np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], (n, 1))
    return G


def design(G, groups):
    return np.hstack([G[g] for g in groups])


# ---- loaded once at import ---------------------------------------------------------------------------------------
MODEL_PATH = HERE / "model.pkl"
MODEL = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
STATIONS_PATH = HERE / "bihar_stations.csv"
STATIONS = pd.read_csv(STATIONS_PATH, dtype={"sensor_id": str}).set_index("sensor_id") if STATIONS_PATH.exists() else None
CTX = None
if MODEL is not None and STATIONS is not None:
    STATIONS = STATIONS.loc[MODEL["sensor_ids"]]
    CTX = make_context(STATIONS.latitude.values, STATIONS.longitude.values, MODEL["region_labels"])


def _window(history, issue_time, ids):
    """Last MIN_HISTORY_H hourly rows ending at issue_time, columns in model order, gaps filled defensively."""
    hours = pd.date_range(issue_time - pd.Timedelta(hours=MIN_HISTORY_H - 1), issue_time, freq="h")
    H = history.loc[hours[0]:issue_time].copy()                    # never reads anything after issue_time
    H.columns = H.columns.astype(str)
    H = H.reindex(index=hours, columns=ids).apply(pd.to_numeric, errors="coerce")
    H = H.ffill().bfill()                                           # only fills gaps *within* the past window
    H = H.T.fillna(H.mean(axis=1)).T                                # a station with no data: network mean
    return H.fillna(0.0).to_numpy(dtype=float)


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """history: wide hourly table (DatetimeIndex 'timestamp', one string column per sensor_id),
    every hour from 1 Jan 2024 00:00 up to and including issue_time.
    issue_time: 12:00 on some day (IST).
    Returns predicted PM2.5 for issue_time + 24 h, indexed by sensor_id (all 468 stations)."""
    issue_time = pd.Timestamp(issue_time)
    ids = list(MODEL["sensor_ids"])
    Xw = _window(history, issue_time, ids)
    G = group_features(Xw, len(Xw) - 1, LEAD_H, CTX, issue_time)
    pred = MODEL["model"].predict(design(G, MODEL["groups"]))
    persistence = Xw[-1]
    pred = np.where(np.isfinite(pred), pred, persistence)          # safety net, never expected to trigger
    return pd.Series(np.clip(pred, 0, None), index=pd.Index(ids, name="sensor_id"), name="pm25_forecast")
