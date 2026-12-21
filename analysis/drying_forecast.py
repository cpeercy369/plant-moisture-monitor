"""Out-of-sample test of soil-moisture drying models.

Fit drying models to the measured moisture after the Sep 28 watering, using
only data recorded BEFORE the 130-hour logging gap (Oct 8 10:32 -> Oct 13 20:57),
then score their predictions against the readings recorded AFTER the gap.

Models
  persistence : moisture stays at the last training level (naive baseline)
  linear      : M(t) = a + b t
  exponential : M(t) = M_inf + (M0 - M_inf) exp(-t / tau)   (Newton-style drying)

Uncertainty: block bootstrap that resamples whole calendar days of training
data (adjacent 30-min bins are strongly autocorrelated, so bins are not
independent samples).

Usage:  python drying_forecast.py path/to/smart_nursery_data.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent.parent   # top of the repo
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "smart_nursery_data.csv"
FIG, RES = ROOT / "figures", ROOT / "results"

WATERED = pd.Timestamp("2026-09-28 12:00")      # first bin after the watering step
GAP_START = pd.Timestamp("2026-10-08 10:33")     # last training reading is 10:32:52
GAP_END = pd.Timestamp("2026-10-13 20:57")
# Short episodes where the reading jumped ~5 points and then fell back to the
# prior level within hours. A real watering does not reverse like that, so
# these are treated as sensor/contact offsets and excluded from fitting.
OFFSETS = [("2026-10-01 09:30", "2026-10-01 10:29"),   # noisy burst, max 64
           ("2026-10-04 12:30", "2026-10-04 13:59"),
           ("2026-10-06 19:30", "2026-10-07 09:59")]
BIN = "30min"

# ---------------------------------------------------------------- load + clean
df = pd.read_csv(CSV, dtype=str)
df = df[df["Timestamp"] != "Timestamp"]                      # repeated headers
df["t"] = pd.to_datetime(df["Timestamp"], errors="coerce")
df["M"] = pd.to_numeric(df["Moisture_Pct"], errors="coerce")
df = df.dropna(subset=["t", "M"]).sort_values("t")
m = df.set_index("t")["M"].resample(BIN).median().dropna()

m = m[m.index >= WATERED]
is_offset = pd.Series(False, index=m.index)
for a, b in OFFSETS:
    is_offset |= (m.index >= a) & (m.index <= b)

train = m[(m.index < GAP_START) & ~is_offset]
test = m[m.index >= GAP_END]
excluded = m[is_offset]

hrs = lambda idx: (idx - WATERED).total_seconds().to_numpy() / 3600


def expo(t, m_inf, m0, tau):
    return m_inf + (m0 - m_inf) * np.exp(-t / tau)


def fit_models(t, y):
    lin = np.polyfit(t, y, 1)
    p0 = [y.min() - 5, y[:5].mean(), 200]
    ex, _ = curve_fit(expo, t, y, p0=p0,
                      bounds=([0, 0, 1], [y.min(), 100, 1e5]), maxfev=20000)
    return lin, ex, y[-5:].mean()


def predict(params, t):
    lin, ex, last = params
    return {"persistence": np.full_like(t, last, dtype=float),
            "linear": np.polyval(lin, t),
            "exponential": expo(t, *ex)}


t_tr, y_tr = hrs(train.index), train.to_numpy()
t_te, y_te = hrs(test.index), test.to_numpy()
params = fit_models(t_tr, y_tr)
pred_te = predict(params, t_te)

# --------------------------------------------------------- block bootstrap
rng = np.random.default_rng(0)
days = train.index.normalize().unique()
t_grid = np.linspace(0, t_te.max(), 400)
boot = {k: [] for k in pred_te}
for _ in range(500):
    pick = rng.choice(days, size=len(days), replace=True)
    s = pd.concat([train[train.index.normalize() == d] for d in pick])
    try:
        p = fit_models(hrs(s.index), s.to_numpy())
    except RuntimeError:
        continue
    for k, v in predict(p, t_grid).items():
        boot[k].append(v)
band = {k: np.percentile(np.array(v), [5, 95], axis=0) for k, v in boot.items()}

# ------------------------------------------------------------------ report
lin, ex, last = params
rows = []
for k, yhat in pred_te.items():
    err = yhat - y_te
    tr_rmse = np.sqrt(np.mean((predict(params, t_tr)[k] - y_tr) ** 2))
    rows.append({"model": k,
                 "train_RMSE": round(tr_rmse, 2),
                 "test_RMSE": round(np.sqrt(np.mean(err ** 2)), 2),
                 "test_bias": round(err.mean(), 2),
                 "error_at_end": round(err[-1], 2)})
report = pd.DataFrame(rows)
print(f"Training: {train.index.min()} -> {train.index.max()}  ({len(train)} bins, "
      f"{len(excluded)} offset bins excluded)")
print(f"Test:     {test.index.min()} -> {test.index.max()}  ({len(test)} bins)")
print(f"Linear slope: {lin[0]:.4f} pts/h ({lin[0]*24:.2f} pts/day)")
print(f"Exponential: M_inf={ex[0]:.1f}, M0={ex[1]:.1f}, tau={ex[2]:.0f} h")
obs_slope = np.polyfit(t_te, y_te, 1)[0]
print(f"Observed slope after gap: {obs_slope:.4f} pts/h ({obs_slope*24:.2f} pts/day)")
print(report.to_string(index=False))
report.to_csv(RES / "drying_forecast_scores.csv", index=False)

# ------------------------------------------------------------------ figure
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"exponential": "#257de0", "linear": "#f47230", "persistence": "#00b894"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 7.2), height_ratios=[3, 1.4],
                              constrained_layout=True)
to_time = lambda h: WATERED + pd.to_timedelta(h, unit="h")

ax.axvspan(GAP_START, GAP_END, color="#f2f2f2", zorder=0)
ax.text(GAP_START + (GAP_END - GAP_START) / 2, 37.6, "130 h logging gap\n(no data)",
        ha="center", va="top", color=INK2, fontsize=9)
ax.axvline(GAP_END, color=INK2, lw=1, ls=":")
ax.text(GAP_END, 19.4, "  forecast scored here →", color=INK2, fontsize=9, va="bottom")

for k, c in COL.items():
    lo, hi = band[k]
    ax.fill_between(to_time(t_grid), lo, hi, color=c, alpha=0.12, lw=0)
    ax.plot(to_time(t_grid), predict(params, t_grid)[k], color=c, lw=2)
    ax.annotate(k, (to_time(t_grid[-1]), predict(params, t_grid)[k][-1]),
                xytext=(6, 0), textcoords="offset points", va="center",
                color=INK, fontsize=9)

ax.plot(train.index, train, "o", ms=3.5, color=INK, label="measured, used to fit")
ax.plot(test.index, test, "o", ms=3.5, mfc="white", mec=INK, mew=1.2,
        label="measured, held out (after gap)")
ax.plot(excluded.index, excluded, "x", ms=4, color=INK2,
        label="offset episodes (excluded)")
ax.set_ylabel("Soil moisture (sensor-scale %)")
ax.set_ylim(19, 38.5)
ax.set_xlim(WATERED - pd.Timedelta("6h"), test.index.max() + pd.Timedelta("40h"))
ax.legend(loc="lower left", frameon=False, fontsize=9)
ax.set_title("Can drying before the gap predict moisture after it?  "
             "30-min medians; bands = 90% day-block bootstrap",
             loc="left", fontsize=11, color=INK)

for k, c in COL.items():
    ax2.plot(test.index, pred_te[k] - y_te, "o", ms=3, color=c)
    r = report.set_index("model").loc[k]
    ax2.annotate(f"{k}  RMSE {r.test_RMSE}", (test.index[-1], (pred_te[k] - y_te)[-1]),
                 xytext=(6, 0), textcoords="offset points", va="center",
                 color=INK, fontsize=9)
ax2.axhline(0, color=INK2, lw=1)
ax2.set_ylabel("Prediction − measured\n(+ = too wet)")
ax2.set_xlim(test.index.min() - pd.Timedelta("6h"), test.index.max() + pd.Timedelta("60h"))

for a in (ax, ax2):
    a.grid(axis="y", color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(FIG / "drying_forecast.png", dpi=160)
print("saved", FIG / "drying_forecast.png")
