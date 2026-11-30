"""Figures + extra statistics for the manuscript (reads ../results, recomputes ETTh2 24 h stream)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import mtesn as M
R = json.load(open("../results/results.json")); out = "../figs/"
import os; os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
C = {"Ensemble Gaussian": "#9e9e9e", "Split conformal": "#d95f02", "Normalised split conformal": "#e6ab02",
     "Delayed ACI": "#1b9e77", "Normalised delayed ACI (proposed)": "#7570b3"}
LBL = {"Ensemble Gaussian": "Ensemble spread (Gaussian)", "Split conformal": "Split CP",
       "Normalised split conformal": "Normalised split CP", "Delayed ACI": "H-ACI",
       "Normalised delayed ACI (proposed)": "Normalised H-ACI"}
# Fig 2: coverage
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for ax, (n, r) in zip(axs, R.items()):
    hs = list(r["intervals"]); x = np.arange(len(hs)); w = 0.16
    for i, k in enumerate(C):
        ax.bar(x + (i - 2) * w, [r["intervals"][h][k]["coverage"] for h in hs], w, color=C[k], label=LBL[k])
    ax.axhline(0.9, ls="--", c="k", lw=0.8); ax.set_xticks(x, [f"{h} h" for h in hs]); ax.set_title(n)
    ax.set_ylim(0, 1.02)
axs[0].set_ylabel("Empirical coverage (target 0.90)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out + "fig2_coverage.png", dpi=300); plt.close()
# Fig 3: rolling coverage ETTh2 24 h (recompute ensemble)
D = M.load("ETTh2", "../data"); b = R["ETTh2"]["best_multi"]; leads = D["leads"]; idx = D["idx"]
n = idx["te"][1]; Y = M.targets(D["y"], leads, n)
E = np.stack([M.esn_forecast(D, b["leaks"], 400, b["rho"], b["isc"], b["lam"], seed=k) for k in range(10)])
mu = E.mean(0); j = 2; h = leads[j]; v0, v1 = idx["va"]; vm = (v0 + v1) // 2; t0, t1 = idx["te"]
cal = slice(vm, v1 - max(leads)); rc = Y[cal, j] - mu[cal, j]
yt, mt = Y[t0:t1, j], mu[t0:t1, j]; ok = ~np.isnan(yt); yt, mt = yt[ok], mt[ok]
q = M.split_conformal(rc); qa = M.delayed_aci(rc, yt - mt, h)
assert abs(np.mean(np.abs(yt - mt) <= qa) - R["ETTh2"]["intervals"]["24"]["Delayed ACI"]["coverage"]) < 1e-9
win = 24 * 7
roll = lambda c: pd.Series(c.astype(float)).rolling(win).mean()
dates = pd.read_csv("../data/ETTh2.csv", parse_dates=["date"])["date"].values[t0 + h:t0 + h + len(yt)]
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True)
sd, m0 = D["sd"], D["mu"]
ax[0].plot(dates, yt * sd + m0, c="k", lw=0.6, label="Observed OT")
ax[0].fill_between(dates, (mt - qa) * sd + m0, (mt + qa) * sd + m0, color=C["Delayed ACI"], alpha=0.35, lw=0, label="90 % H-ACI interval")
ax[0].plot(dates, (mt + q) * sd + m0, c=C["Split conformal"], lw=0.6, ls="--", label="Split CP bounds")
ax[0].plot(dates, (mt - q) * sd + m0, c=C["Split conformal"], lw=0.6, ls="--")
ax[0].set_ylabel("Oil temperature (°C)"); ax[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
ax[1].plot(dates, roll(np.abs(yt - mt) <= q), c=C["Split conformal"], label="Split CP")
ax[1].plot(dates, roll(np.abs(yt - mt) <= qa), c=C["Delayed ACI"], label="H-ACI")
ax[1].axhline(0.9, ls="--", c="k", lw=0.8); ax[1].set_ylabel("7-day rolling coverage"); ax[1].legend(frameon=False, fontsize=7)
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out + "fig3_etth2_stream.png", dpi=300); plt.close()
# Fig 4: gamma sensitivity
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
for nme, r in R.items():
    g = sorted(r["gamma"], key=float)
    ax[0].plot([float(x) for x in g], [r["gamma"][x]["coverage"] for x in g], "o-", label=nme)
    ax[1].plot([float(x) for x in g], [r["gamma"][x]["winkler"] for x in g], "o-", label=nme)
for a in ax: a.set_xscale("symlog", linthresh=1e-3); a.set_xlabel(r"ACI step size $\gamma$")
ax[0].axhline(0.9, ls="--", c="k", lw=0.8); ax[0].set_ylabel("Coverage (24 h)"); ax[1].set_ylabel("Winkler score (24 h)")
ax[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(out + "fig4_gamma.png", dpi=300); plt.close()
# distribution shift statistics (original units)
st = {}
for nme in R:
    D = M.load(nme, "../data"); y = D["y"] * D["sd"] + D["mu"]
    st[nme] = {k: dict(mean=float(y[a:b].mean()), std=float(y[a:b].std())) for k, (a, b) in D["idx"].items()}
json.dump(st, open("../results/shift_stats.json", "w"), indent=1); print(json.dumps(st, indent=1))
