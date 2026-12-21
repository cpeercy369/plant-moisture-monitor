"""S-curve (logistic) drying model across two cycles, plus environment physics.

Usage:  python s_curve_and_environment.py path/to/smart_nursery_data.csv

Outputs (next to this script):
  s_curve_fit.png        logistic fits, out-of-sample forecast, ceiling sensitivity
  humidity_physics.png   measured RH vs RH predicted from temperature alone
  sunrise_tracking.png   morning light onset vs computed sunrise
  results.txt            every number quoted in README.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import curve_fit
from scipy.stats import theilslopes

ROOT = Path(__file__).resolve().parent.parent   # top of the repo
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "smart_nursery_data.csv"
FIG, RES = ROOT / "figures", ROOT / "results"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})


def tidy(ax, dates=False):
    if dates:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


# ------------------------------------------------------------------ load
df = pd.read_csv(CSV, dtype=str)
df = df[df["Timestamp"] != "Timestamp"]
df["t"] = pd.to_datetime(df["Timestamp"], errors="coerce")
df = df.dropna(subset=["t"]).sort_values("t").set_index("t")
for src, dst in [("Light_Level", "L"), ("Temperature_C", "Tc"),
                 ("Humidity_Pct", "RH"), ("Moisture_Pct", "M")]:
    df[dst] = pd.to_numeric(df[src], errors="coerce")
df = df[["L", "Tc", "RH", "M"]]
df.loc[df.L > 1023, "L"] = np.nan          # one corrupted row (456453)

# ====================================================================
# Part 1: logistic drying curve across both cycles
# ====================================================================
m = df.M.resample("30min").mean().dropna()
OFFSETS = [("2026-10-01 09:30", "2026-10-01 10:29"),
           ("2026-10-04 12:30", "2026-10-04 13:59"),
           ("2026-10-06 19:30", "2026-10-07 09:59")]
bad = pd.Series(False, index=m.index)
for a, b in OFFSETS:
    bad |= (m.index >= a) & (m.index <= b)

# Cycle 1 starts after the 32 -> 24 step that happened inside a 5.5 h logging
# gap on Sep 24 (followed by 16 h of no change: a disturbance, not drying).
C1_START, WATER = pd.Timestamp("2026-09-24 16:30"), pd.Timestamp("2026-09-28 12:00")
GAP_START, GAP_END = pd.Timestamp("2026-10-08 10:33"), pd.Timestamp("2026-10-13 20:57")
c1 = m[(m.index >= C1_START) & (m.index < "2026-09-28 10:00")]
c2 = m[(m.index >= WATER) & ~bad]
c2_train, c2_test = c2[c2.index < GAP_START], c2[c2.index >= GAP_END]
hrs = lambda idx, t0: (idx - t0).total_seconds().to_numpy() / 3600


def logistic(t, U, L, s, t0):
    """Falls from ceiling U to floor L; centre t0; width s (hours)."""
    return L + (U - L) / (1 + np.exp((t - t0) / s))


def transfer(U):
    """Fit cycle 1 for the floor L; reuse U and L on cycle 2 pre-gap; score post-gap."""
    (L, s1, t01), _ = curve_fit(lambda t, L, s, t0: logistic(t, U, L, s, t0),
                                hrs(c1.index, C1_START), c1.to_numpy(),
                                p0=[14, 20, -10], maxfev=20000)
    f2 = lambda t, s, t0: logistic(t, U, L, s, t0)
    (s2, t02), cov = curve_fit(f2, hrs(c2_train.index, WATER), c2_train.to_numpy(),
                               p0=[100, 400], maxfev=20000)
    err = f2(hrs(c2_test.index, WATER), s2, t02) - c2_test.to_numpy()
    return dict(U=U, L=L, s1=s1, t01=t01, s2=s2, t02=t02,
                rmse=np.sqrt(np.mean(err ** 2)), bias=err.mean())


# Arduino's integer map() truncates: a printed 35 means the true value was in [35, 36).
U_MAIN = 35.5
main = transfer(U_MAIN)
sweep = pd.DataFrame([transfer(U) for U in np.arange(35.0, 38.01, 0.25)])

# straight-line baseline on the same split (from drying_forecast.py)
lin = np.polyfit(hrs(c2_train.index, WATER), c2_train.to_numpy(), 1)
lin_err = np.polyval(lin, hrs(c2_test.index, WATER)) - c2_test.to_numpy()
lin_rmse = np.sqrt(np.mean(lin_err ** 2))

# Same shape AND speed as cycle 1 (only the start time free): does it transfer?
f_same = lambda t, t0: logistic(t, U_MAIN, main["L"], main["s1"], t0)
(t0_same,), _ = curve_fit(f_same, hrs(c2_train.index, WATER), c2_train.to_numpy(), p0=[200])
same_err = f_same(hrs(c2_test.index, WATER), t0_same) - c2_test.to_numpy()

say("== Part 1: logistic drying model ==")
say(f"Cycle 1 ({len(c1)} bins), cycle 2 train ({len(c2_train)}), test ({len(c2_test)})")
say(f"U fixed at {U_MAIN}. Cycle 1 fit: floor L = {main['L']:.1f}, width s1 = {main['s1']:.0f} h")
say(f"Cycle 2 fit (pre-gap): width s2 = {main['s2']:.0f} h, centre = {main['t02']:.0f} h after watering "
    f"({WATER + pd.Timedelta(hours=main['t02']):%b %d %H:%M})")
for k, s in (("cycle 1", main["s1"]), ("cycle 2", main["s2"])):
    say(f"  max drying speed {k}: (U-L)/(4s) = {(U_MAIN - main['L']) / (4 * s):.3f} pts/h")
say(f"Post-gap test RMSE: logistic {main['rmse']:.2f} (bias {main['bias']:+.2f}), "
    f"straight line {lin_rmse:.2f} (bias {lin_err.mean():+.2f}), "
    f"logistic forced to cycle-1 speed {np.sqrt(np.mean(same_err**2)):.2f} (bias {same_err.mean():+.2f})")
say("Ceiling sensitivity:\n" + sweep[["U", "L", "s1", "s2", "rmse", "bias"]].round(2).to_string(index=False))

fig = plt.figure(figsize=(11, 8), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], width_ratios=[1.6, 1])
ax = fig.add_subplot(gs[0, :])
tt1 = np.linspace(-10, 100, 300)
tt2 = np.linspace(0, hrs(c2_test.index[-1:], WATER)[0] + 30, 600)
ax.axvspan(hrs(pd.DatetimeIndex([GAP_START]), WATER)[0], hrs(pd.DatetimeIndex([GAP_END]), WATER)[0],
           color=SHADE, zorder=0)
ax.text(hrs(pd.DatetimeIndex([GAP_START]), WATER)[0] + 4, 36.6, "130 h logging gap", color=INK2, fontsize=9)
# cycle 1 drawn on the cycle-2 clock, shifted so the two S-curves can be compared
shift = main["t02"] - main["t01"]
ax.plot(hrs(c1.index, C1_START) + shift, c1, "o", ms=3, color=ORANGE, alpha=0.8)
ax.plot(tt1 + shift, logistic(tt1, U_MAIN, main["L"], main["s1"], main["t01"]), color=ORANGE, lw=2)
ax.annotate("cycle 1 (Sep 24–28), shifted in time\nto line up with cycle 2's centre",
            (shift + 60, logistic(60, U_MAIN, main["L"], main["s1"], main["t01"])),
            xytext=(-140, -40), textcoords="offset points", color=INK, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.plot(hrs(c2_train.index, WATER), c2_train, "o", ms=3, color=INK, label="cycle 2, used to fit")
ax.plot(hrs(c2_test.index, WATER), c2_test, "o", ms=3.5, mfc="white", mec=INK, mew=1.1,
        label="cycle 2, held out (after gap)")
ax.plot(tt2, logistic(tt2, U_MAIN, main["L"], main["s2"], main["t02"]), color=BLUE, lw=2)
ax.annotate("cycle 2 logistic fit", (tt2[-1], logistic(tt2[-1], U_MAIN, main["L"], main["s2"], main["t02"])),
            xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.axhline(main["L"], color=INK2, lw=0.8, ls=":")
ax.text(5, main["L"] + 0.3, f"floor L ≈ {main['L']:.0f} (fit to cycle 1)", color=INK2, fontsize=9)
ax.set_xlabel("Hours since Sep 28 watering")
ax.set_ylabel("Soil moisture (sensor-scale %)")
ax.set_xlim(-10, tt2[-1] + 110)
ax.set_ylim(main["L"] - 1, 37.5)
ax.legend(loc="upper right", frameon=False, fontsize=9)
ax.set_title(f"Same ceiling ({U_MAIN}) and floor ({main['L']:.1f}), different speed: "
             f"cycle 2 dried {main['s2'] / main['s1']:.1f}× more slowly than cycle 1", loc="left", fontsize=11)
tidy(ax)

ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(sweep.U, sweep.rmse, "-o", color=BLUE, ms=4, lw=2)
ax2.axhline(lin_rmse, color=ORANGE, lw=2, ls="--")
ax2.text(sweep.U.max(), lin_rmse, f"straight line {lin_rmse:.2f}", ha="right", va="bottom",
         fontsize=9, color=INK)
ax2.axvline(U_MAIN, color=INK2, lw=0.8, ls=":")
ax2.text(U_MAIN + 0.05, sweep.rmse.max(), "35.5: midpoint of a\ntruncated reading of 35",
         fontsize=8.5, color=INK2, va="top")
ax2.set_xlabel("Assumed ceiling U (wet-soil reading)")
ax2.set_ylabel("Forecast RMSE after gap")
ax2.set_title("The forecast depends on one assumption", loc="left", fontsize=10)
tidy(ax2)

ax3 = fig.add_subplot(gs[1, 1])
uu = np.linspace(-6, 6, 200)
ax3.plot(uu, 1 / (1 + np.exp(uu)), color=INK, lw=2)
for x0, lab, off in ((-5, "wet plateau:\nreading barely moves", (0, -34)),
                     (0, "steep middle:\nfastest change", (10, 4)),
                     (3.2, "dry floor", (0, 12))):
    ax3.annotate(lab, (x0, 1 / (1 + np.exp(x0))), xytext=off, textcoords="offset points",
                 fontsize=8.5, color=INK)
ax3.set_xlabel("(t − t₀) / s")
ax3.set_ylabel("(M − L) / (U − L)")
ax3.set_title("Logistic shape, normalised", loc="left", fontsize=10)
tidy(ax3)
fig.savefig(FIG / "s_curve_fit.png", dpi=160)
plt.close(fig)

# ====================================================================
# Part 2: does the soil dry faster in the light? (and why we can't tell)
# ====================================================================
say("\n== Part 2: day vs night drying ==")
b30 = df.resample("30min").mean()
rng = np.random.default_rng(1)
for name, (a, b) in {"cycle 1": (C1_START, "2026-09-28 10:00"),
                     "cycle 2 post-gap": (GAP_END, "2026-10-17 11:00")}.items():
    x = b30[a:b].copy()
    x["rate"] = x.M.diff() * 2                          # points per hour
    x = x.dropna(subset=["rate"])
    x["lit"] = x.L > 100
    r = x.groupby("lit").rate.mean()
    days = x.index.normalize().unique()
    diffs = []
    for _ in range(2000):
        s = pd.concat([x[x.index.normalize() == d] for d in rng.choice(days, len(days))])
        g = s.groupby("lit").rate.mean()
        if len(g) == 2:
            diffs.append(g[True] - g[False])
    lo, hi = np.percentile(diffs, [5, 95])
    say(f"{name}: lit {r[True]:+.3f} pts/h, dark {r[False]:+.3f} pts/h, "
        f"lit-minus-dark 90% CI [{lo:+.3f}, {hi:+.3f}]")
one = df.M.resample("30min").agg(lambda v: v.nunique() == 1 if len(v) else np.nan).dropna()
say(f"30-min windows where every moisture reading is the same integer: {one.astype(bool).mean():.0%}")

# ====================================================================
# Part 3: humidity physics
# ====================================================================
say("\n== Part 3: humidity ==")
h = df.resample("1h").mean().dropna()
es = lambda T: 0.6108 * np.exp(17.27 * T / (T + 237.3))      # kPa, Tetens
h["es"] = es(h.Tc)
h["e"] = h.es * h.RH / 100                                     # actual vapour pressure
h["VPD"] = h.es - h.e
h["AH"] = 2165 * h.e / (h.Tc + 273.15)                         # g/m^3
# (1) average day: does temperature alone reproduce the daily RH rhythm?
day = h.groupby(h.index.hour)[["Tc", "RH", "e"]].mean()
day["RH_Tonly"] = 100 * day.e.mean() / es(day.Tc)            # vapour held at its mean
# (2) day to day: is it temperature or the amount of vapour?
dly_all = h.resample("1D").mean()
dly = dly_all.dropna(subset=["RH"]).copy()
dly["RH_vonly"] = 100 * dly.e / es(h.Tc.mean())               # temperature held at its mean
dly["RH_Tonly"] = 100 * h.e.mean() / es(dly.Tc)
dly_all["RH_vonly"] = 100 * dly_all.e / es(h.Tc.mean())
dly_all["RH_Tonly"] = 100 * h.e.mean() / es(dly_all.Tc)
within = (h.RH - h.groupby(h.index.normalize()).RH.transform("mean")).var()
between = dly.RH.var()
say(f"Mean vapour pressure {h.e.mean():.3f} kPa, absolute humidity {h.AH.mean():.1f} g/m^3")
say(f"Average-day RH swing {day.RH.max() - day.RH.min():.1f} pts; temperature-only prediction "
    f"{day.RH_Tonly.max() - day.RH_Tonly.min():.1f} pts; r = {np.corrcoef(day.RH, day.RH_Tonly)[0, 1]:.2f}")
say(f"Daily means: r(RH, vapour-only) = {np.corrcoef(dly.RH, dly.RH_vonly)[0, 1]:.2f}, "
    f"r(RH, temperature-only) = {np.corrcoef(dly.RH, dly.RH_Tonly)[0, 1]:.2f}")
say(f"RH variance within days {within:.1f}, between daily means {between:.1f} (pts^2)")
say(f"VPD median {h.VPD.median():.2f} kPa (5-95%: {h.VPD.quantile(.05):.2f}-{h.VPD.quantile(.95):.2f})")
for name, (a, b) in {"cycle 1": (C1_START, "2026-09-28 10:00"),
                     "cycle 2 pre-gap": (WATER, GAP_START),
                     "cycle 2 post-gap": (GAP_END, "2026-10-17 11:00")}.items():
    x = h[a:b]
    say(f"  {name}: T {x.Tc.mean():.1f} C, RH {x.RH.mean():.0f}%, VPD {x.VPD.mean():.2f} kPa, "
        f"lit hours {(x.L > 100).mean():.0%}")

fig, (ax, axb) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True,
                              width_ratios=[1, 1.5])
ax.plot(day.index, day.RH, color=INK, lw=2)
ax.plot(day.index, day.RH_Tonly, color=BLUE, lw=2)
ax.annotate("measured", (23, day.RH.iloc[-1]), xytext=(6, -10), textcoords="offset points",
            va="center", fontsize=9, color=INK)
ax.annotate("temperature\nonly", (23, day.RH_Tonly.iloc[-1]), xytext=(6, 10),
            textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_xlim(0, 28)
ax.set_xticks([0, 6, 12, 18, 23])
ax.set_xlabel("Hour of day")
ax.set_ylabel("Relative humidity (%)")
ax.set_title("Average day: the daily RH rhythm is\nmostly the thermometer effect", loc="left", fontsize=10)
tidy(ax)
axb.plot(dly_all.index, dly_all.RH, "o-", color=INK, lw=2, ms=4)
axb.plot(dly_all.index, dly_all.RH_vonly, "o-", color=AQUA, lw=2, ms=4)
axb.plot(dly_all.index, dly_all.RH_Tonly, "o-", color=BLUE, lw=2, ms=4)
for col, lab in (("RH", "measured"), ("RH_vonly", "water vapour only"), ("RH_Tonly", "temperature only")):
    axb.annotate(lab, (dly.index[-1], dly[col].iloc[-1]), xytext=(6, 0),
                 textcoords="offset points", va="center", fontsize=9, color=INK)
axb.set_xlim(dly.index[0] - pd.Timedelta("1D"), dly.index[-1] + pd.Timedelta("4D"))
axb.set_ylabel("Relative humidity (%)")
axb.set_title("Day to day: RH follows how much water vapour is in the air\n(daily means; gaps have no data)",
              loc="left", fontsize=10)
tidy(axb, dates=True)
fig.savefig(FIG / "humidity_physics.png", dpi=160)
plt.close(fig)

# ====================================================================
# Part 4: the light sensor sees the sunrise
# ====================================================================
say("\n== Part 4: sunrise ==")
LAT, LON, UTC_OFF = 38.99, -76.94, -4      # College Park, MD (assumed), EDT


def sun_times(day):
    """NOAA approximate solar equations -> (sunrise, sunset) in local decimal hours."""
    g = 2 * np.pi / 365 * (day.dayofyear - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    lat = np.radians(LAT)
    ha = np.degrees(np.arccos(np.cos(np.radians(90.833)) / (np.cos(lat) * np.cos(dec))
                              - np.tan(lat) * np.tan(dec)))
    noon = 720 - 4 * LON - eqt
    return (noon - 4 * ha) / 60 + UTC_OFF, (noon + 4 * ha) / 60 + UTC_OFF


l5 = df.L.resample("5min").median()
rows = []
for day in pd.date_range("2026-09-24", "2026-10-17"):
    w = l5[day + pd.Timedelta("5h"):day + pd.Timedelta("10h")].dropna()
    if len(w) < 50:                                    # need most of the morning logged
        continue
    on = w[w > 50]
    if on.empty:
        continue
    onset = on.index[0].hour + on.index[0].minute / 60
    rows.append(dict(day=day, onset=onset, sunrise=sun_times(day)[0]))
sr = pd.DataFrame(rows)
sr["lag_min"] = (sr.onset - sr.sunrise) * 60
early = sr[sr.lag_min < -30]                       # indoor lights on before dawn
for _, r in early.iterrows():
    say(f"  excluded {r.day:%b %d}: light on at {r.onset:.2f} h, before sunrise (room lights)")
sr = sr[sr.lag_min >= -30]
d = (sr.day - sr.day.min()).dt.days
slope_obs = theilslopes(sr.onset, d)[0] * 60
slope_sun = np.polyfit(d, sr.sunrise, 1)[0] * 60
say(f"{len(sr)} mornings usable. Light onset lags sunrise by median {sr.lag_min.median():.0f} min "
    f"(range {sr.lag_min.min():.0f} to {sr.lag_min.max():.0f})")
say(f"Trend: onset later by {slope_obs:.1f} min/day; sunrise later by {slope_sun:.1f} min/day")

fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
dd = pd.date_range("2026-09-23", "2026-10-18")
ax.plot(dd, [sun_times(x)[0] for x in dd], color=BLUE, lw=2)
ax.annotate("computed sunrise", (dd[-1], sun_times(dd[-1])[0]), xytext=(6, 0),
            textcoords="offset points", va="center", fontsize=9, color=INK)
ax.plot(sr.day, sr.onset, "o", ms=7, color=INK, label="light sensor first > 50 counts")
ax.set_ylabel("Local time (h, EDT), later ↓")
ax.invert_yaxis()
ax.set_xlim(dd[0], dd[-1] + pd.Timedelta("5D"))
ax.legend(loc="lower left", frameon=False, fontsize=9)
ax.set_title(f"Morning light arrives a median {sr.lag_min.median():.0f} min after sunrise "
             "(College Park, MD assumed)", loc="left", fontsize=11)
tidy(ax, dates=True)
fig.savefig(FIG / "sunrise_tracking.png", dpi=160)
plt.close(fig)

(RES / "results.txt").write_text("\n".join(LOG) + "\n")
say("\nsaved figures to", FIG, "and results.txt to", RES)
