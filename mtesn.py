"""
Multi-timescale echo state network (MT-ESN) ensembles with horizon-aware
adaptive conformal prediction for transformer oil-temperature forecasting.

Reproduces every number reported in the manuscript.
Usage:  python mtesn.py --data_dir ../data --out ../results
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from scipy import stats, sparse
from scipy.sparse.linalg import eigs
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

COLS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
LEAD_HOURS = [1, 6, 24, 48]
ALPHA_MISCOV = 0.10  # target 90 % intervals


# ---------------------------------------------------------------- data
def load(name, data_dir):
    df = pd.read_csv(os.path.join(data_dir, name + ".csv"), parse_dates=["date"])
    spd = 24 if name.startswith("ETTh") else 96          # steps per day
    # standard ETT split: 12 / 4 / 4 months
    m = 30 * spd
    tr, va, te = 12 * m, 4 * m, 4 * m
    X = df[COLS].values.astype(np.float64)
    mu, sd = X[:tr].mean(0), X[:tr].std(0)
    Z = (X - mu) / sd
    hr = df["date"].dt.hour.values + df["date"].dt.minute.values / 60
    dw = df["date"].dt.dayofweek.values
    T = np.c_[np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
              np.sin(2 * np.pi * dw / 7), np.cos(2 * np.pi * dw / 7)]
    U = np.c_[Z, T]
    idx = dict(tr=(0, tr), va=(tr, tr + va), te=(tr + va, tr + va + te))
    return dict(name=name, U=U, y=Z[:, -1], sd=sd[-1], mu=mu[-1], spd=spd, idx=idx,
                leads=[h * spd // 24 for h in LEAD_HOURS])


def targets(y, leads, n):
    """Y[t, j] = y[t + lead_j]; NaN beyond series end."""
    Y = np.full((n, len(leads)), np.nan)
    for j, h in enumerate(leads):
        Y[: n - h, j] = y[h:n]
    return Y


# ---------------------------------------------------------------- ESN
class ESN:
    def __init__(self, n_in, N=400, rho=0.9, in_scale=0.5, leaks=(0.3,),
                 density=0.05, seed=0):
        rng = np.random.default_rng(seed)
        W = sparse.random(N, N, density=density, random_state=rng,
                          data_rvs=lambda k: rng.uniform(-1, 1, k)).tocsr()
        ev = abs(eigs(W, k=1, which="LM", return_eigenvectors=False)[0])
        self.W = W * (rho / ev)
        self.Win = rng.uniform(-in_scale, in_scale, (N, n_in + 1))
        g = len(leaks)                       # partition units into groups
        self.a = np.concatenate([np.full(N // g + (i < N % g), l)
                                 for i, l in enumerate(leaks)])
        self.N = N

    def states(self, U):
        x = np.zeros(self.N)
        S = np.empty((len(U), self.N))
        Win_u = U @ self.Win[:, 1:].T + self.Win[:, 0]
        for t in range(len(U)):
            x = (1 - self.a) * x + self.a * np.tanh(self.W @ x + Win_u[t])
            S[t] = x
        return S


_STATE_CACHE = {}


def esn_forecast(D, leaks, N, rho, in_scale, lam, seed, washout=200,
                 delta=True, lags=True):
    """delta=True: readout predicts y[t+h]-y[t] (persistence residual).
    lags=True: readout also sees the 48 autoregressive lags used by Ridge-AR."""
    U, idx = D["U"], D["idx"]
    n = idx["te"][1]
    key = (D["name"], tuple(leaks), N, rho, in_scale, seed)
    if key not in _STATE_CACHE:
        esn = ESN(U.shape[1], N=N, rho=rho, in_scale=in_scale, leaks=leaks, seed=seed)
        _STATE_CACHE.clear()
        _STATE_CACHE[key] = esn.states(U[:n])
    S = _STATE_CACHE[key]
    F = np.c_[S, U[:n]]
    st = washout
    if lags:
        X, st0 = lag_features(D)
        F = np.c_[F, X[:, :48]]
        st = max(st, st0)
    Y = targets(D["y"], D["leads"], n)
    base = D["y"][:n, None] if delta else 0.0
    a, b = st, idx["tr"][1] - max(D["leads"])
    rd = Ridge(alpha=lam).fit(F[a:b], (Y - base)[a:b])
    P = np.full((n, len(D["leads"])), np.nan)
    P[st:] = rd.predict(F[st:]) + (base[st:] if delta else 0.0)
    return P


# ---------------------------------------------------------------- baselines
def lag_features(D, n_lags=48):
    U, y, s = D["U"], D["y"], D["spd"] // 24
    n = D["idx"]["te"][1]
    start = n_lags * s
    L = np.stack([np.r_[np.full(k * s, np.nan), y[: n - k * s]]
                  for k in range(n_lags)], 1)
    return np.c_[L, U[:n]], start


def baselines(D, seed=0):
    idx, leads, y = D["idx"], D["leads"], D["y"]
    n = idx["te"][1]
    Y = targets(y, leads, n)
    out = {}
    out["Persistence"] = np.repeat(y[:n, None], len(leads), 1)
    spd = D["spd"]
    sn = np.full((n, len(leads)), np.nan)        # seasonal naive (same hour, previous day)
    for j, h in enumerate(leads):
        k = int(np.ceil(h / spd)) * spd
        sn[k - h:, j] = y[: n - (k - h)]
    out["Seasonal naive"] = sn
    X, st = lag_features(D)
    a, b = st, idx["tr"][1] - max(leads)
    rid, mlp, hgb = (np.full((n, len(leads)), np.nan) for _ in range(3))
    base = y[:n, None]                       # all learned baselines predict
    Yd = Y - base                            # the persistence residual, too
    rid[st:] = Ridge(alpha=1.0).fit(X[a:b], Yd[a:b]).predict(X[st:]) + base[st:]
    m = MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True,
                     max_iter=300, random_state=seed).fit(X[a:b], Yd[a:b])
    mlp[st:] = m.predict(X[st:]) + base[st:]
    for j in range(len(leads)):
        g = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          random_state=seed).fit(X[a:b], Yd[a:b, j])
        hgb[st:, j] = g.predict(X[st:]) + base[st:, 0]
    out["Ridge-AR"], out["MLP"], out["HGB"] = rid, mlp, hgb
    return out


# ---------------------------------------------------------------- conformal
def split_conformal(res_cal, q=1 - ALPHA_MISCOV):
    r = np.sort(np.abs(res_cal))
    k = int(np.ceil((len(r) + 1) * q)) - 1
    return r[min(k, len(r) - 1)]


def delayed_aci(score_cal, score_te, h, alpha=ALPHA_MISCOV, gamma=0.005):
    """Adaptive conformal inference (Gibbs & Candes 2021) with an h-step
    feedback delay: the error of the forecast issued at t is only observed at
    t+h, so the miscoverage level at t is updated with errors up to t-h."""
    pool = list(np.abs(score_cal))
    at, qs, errs = alpha, np.empty(len(score_te)), []
    for t in range(len(score_te)):
        if t >= h:                                   # error now observable
            s_old = abs(score_te[t - h])
            err = float(s_old > qs[t - h])
            at = at + gamma * (alpha - err)
            pool.append(s_old)
        # alpha_t <= 0 would give an infinite interval; as is common in
        # practice we cap it at the largest conformity score seen so far.
        lvl = np.clip(1 - at, 0, 1)
        qs[t] = np.quantile(pool, lvl)
    return qs


def interval_metrics(y, lo, hi, alpha=ALPHA_MISCOV):
    cov = np.mean((y >= lo) & (y <= hi))
    w = hi - lo
    wink = w + 2 / alpha * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return dict(coverage=cov, width=np.mean(w), winkler=np.mean(wink))


def dm_test(e1, e2, h):
    """Diebold-Mariano test on squared errors with Newey-West variance (lag h-1)
    and Harvey et al. small-sample correction. Negative stat => model 1 better."""
    d = e1 ** 2 - e2 ** 2
    T = len(d); dbar = d.mean(); dc = d - dbar
    g = [np.dot(dc[k:], dc[: T - k]) / T for k in range(h)]
    v = (g[0] + 2 * sum(g[1:])) / T
    v = v if v > 0 else g[0] / T
    stat = dbar / np.sqrt(v) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return stat, 2 * stats.t.sf(abs(stat), T - 1)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--datasets", default="ETTh1,ETTh2,ETTm1")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    allres = {}
    for name in A.datasets.split(","):
        t0 = time.time()
        D = load(name, A.data_dir)
        idx, leads = D["idx"], D["leads"]
        n = idx["te"][1]
        Y = targets(D["y"], leads, n)
        v0, v1 = idx["va"]; vm = (v0 + v1) // 2          # tune | calibrate
        t0_, t1_ = idx["te"]
        N = 400

        def val_mse(P):
            return np.nanmean((P[v0:vm] - Y[v0:vm]) ** 2)

        # ---- hyper-parameter search on first half of validation, seed 0
        grid = []
        for leaks in [(1.0,), (0.5,), (0.2,), (0.05,), (1.0, 0.3, 0.05, 0.01)]:
            for rho in [0.8, 0.95]:
                for isc in [0.2, 0.6]:
                    for lam in [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]:
                        P = esn_forecast(D, leaks, N, rho, isc, lam, seed=0)
                        grid.append(dict(leaks=leaks, rho=rho, isc=isc, lam=lam,
                                         mse=val_mse(P)))
        G = pd.DataFrame(grid)
        G.to_csv(os.path.join(A.out, f"{name}_grid.csv"), index=False)
        single = G[G.leaks.apply(len) == 1].sort_values("mse").iloc[0]
        multi = G[G.leaks.apply(len) > 1].sort_values("mse").iloc[0]

        def ens(cfg, variants=False):
            out = {"full": [], "no_lags": [], "no_delta": [], "level_only": []}
            for k in range(A.K):
                f = lambda d, l: esn_forecast(D, cfg.leaks, N, cfg.rho, cfg.isc,
                                              cfg.lam, seed=k, delta=d, lags=l)
                out["full"].append(f(True, True))
                if variants:
                    out["no_lags"].append(f(True, False))
                    out["no_delta"].append(f(False, True))
                    out["level_only"].append(f(False, False))
            return {k: np.stack(v) for k, v in out.items() if v}

        E_st = ens(single)["full"]
        V = ens(multi, variants=True)
        E_mt = V["full"]
        # readout-only control: same ridge readout, same inputs, no reservoir
        X, stx = lag_features(D)
        F0 = np.c_[D["U"][:n], X[:, :48]]
        a_, b_ = stx, idx["tr"][1] - max(leads)
        P0 = np.full((n, len(leads)), np.nan)
        P0[stx:] = Ridge(alpha=multi.lam).fit(F0[a_:b_], (Y - D["y"][:n, None])[a_:b_]
                                             ).predict(F0[stx:]) + D["y"][stx:n, None]
        variants = {"MT-ESN ensemble (proposed)": E_mt.mean(0),
                    "  without AR lags in readout": V["no_lags"].mean(0),
                    "  without persistence-residual target": V["no_delta"].mean(0),
                    "  without both (plain ESN readout)": V["level_only"].mean(0),
                    "  without reservoir (readout only)": P0}
        var_mse = {m: [float(np.nanmean((P[t0_:t1_, j] - Y[t0_:t1_, j]) ** 2))
                       for j in range(len(leads))] for m, P in variants.items()}
        preds = baselines(D)
        preds["ST-ESN (single)"] = E_st[0]
        preds["ST-ESN ensemble"] = E_st.mean(0)
        preds["MT-ESN (single)"] = E_mt[0]
        preds["MT-ESN ensemble"] = E_mt.mean(0)
        seedwise = {"ST": [], "MT": []}
        for key, E in [("ST", E_st), ("MT", E_mt)]:
            for k in range(A.K):
                seedwise[key].append([float(np.nanmean((E[k, t0_:t1_, j] - Y[t0_:t1_, j]) ** 2))
                                      for j in range(len(leads))])

        # ---- point metrics on test (standardised and original units)
        pt = {}
        for m, P in preds.items():
            pt[m] = {}
            for j, h in enumerate(LEAD_HOURS):
                e = P[t0_:t1_, j] - Y[t0_:t1_, j]; ok = ~np.isnan(e)
                pt[m][h] = dict(MSE=float(np.mean(e[ok] ** 2)),
                                MAE=float(np.mean(np.abs(e[ok]))),
                                MAE_degC=float(np.mean(np.abs(e[ok])) * D["sd"]))
        # ---- DM tests: MT-ESN ensemble vs every other model
        dm = {}
        for m in preds:
            if m == "MT-ESN ensemble":
                continue
            dm[m] = {}
            for j, h in enumerate(LEAD_HOURS):
                e1 = preds["MT-ESN ensemble"][t0_:t1_, j] - Y[t0_:t1_, j]
                e2 = preds[m][t0_:t1_, j] - Y[t0_:t1_, j]
                ok = ~(np.isnan(e1) | np.isnan(e2))
                s, p = dm_test(e1[ok], e2[ok], leads[j])
                dm[m][h] = dict(stat=float(s), p=float(p))

        # ---- intervals for MT-ESN ensemble
        mu, sdv = E_mt.mean(0), E_mt.std(0) + 1e-6
        iv = {}
        z = stats.norm.ppf(1 - ALPHA_MISCOV / 2)
        cal = slice(vm, v1 - max(leads))
        for j, h in enumerate(LEAD_HOURS):
            yt, mt, st = Y[t0_:t1_, j], mu[t0_:t1_, j], sdv[t0_:t1_, j]
            ok = ~np.isnan(yt); yt, mt, st = yt[ok], mt[ok], st[ok]
            rc = (Y[cal, j] - mu[cal, j]); sc = sdv[cal, j]
            r = {}
            r["Ensemble Gaussian"] = interval_metrics(yt, mt - z * st, mt + z * st)
            q = split_conformal(rc)
            r["Split conformal"] = interval_metrics(yt, mt - q, mt + q)
            qn = split_conformal(rc / sc)
            r["Normalised split conformal"] = interval_metrics(yt, mt - qn * st, mt + qn * st)
            qa = delayed_aci(rc, yt - mt, leads[j])
            r["Delayed ACI"] = interval_metrics(yt, mt - qa, mt + qa)
            qan = delayed_aci(rc / sc, (yt - mt) / st, leads[j])
            r["Normalised delayed ACI (proposed)"] = interval_metrics(yt, mt - qan * st, mt + qan * st)
            for kk in r:  # widths in degC too
                r[kk]["width_degC"] = r[kk]["width"] * D["sd"]
            iv[h] = r
            if j == 2:   # store a test window for the figure
                np.savez(os.path.join(A.out, f"{name}_fig24h.npz"), y=yt, m=mt,
                         lo=mt - qan * st, hi=mt + qan * st, sd=D["sd"], mu=D["mu"])
        # ---- ablation: ensemble size
        abl = {}
        for k in [1, 2, 5, 10]:
            if k <= A.K:
                P = E_mt[:k].mean(0)
                abl[k] = [float(np.nanmean((P[t0_:t1_, j] - Y[t0_:t1_, j]) ** 2))
                          for j in range(len(leads))]
        # ---- ACI step-size sensitivity at 24 h
        j = 2
        yt, mt, st = Y[t0_:t1_, j], mu[t0_:t1_, j], sdv[t0_:t1_, j]
        ok = ~np.isnan(yt); yt, mt, st = yt[ok], mt[ok], st[ok]
        rc = (Y[cal, j] - mu[cal, j]) / sdv[cal, j]
        gam = {}
        for g in [0.0, 0.001, 0.005, 0.01, 0.05]:
            qa = delayed_aci(rc, (yt - mt) / st, leads[j], gamma=g)
            gam[g] = interval_metrics(yt, mt - qa * st, mt + qa * st)
        # ---- timing
        tt = time.time(); esn_forecast(D, multi.leaks, N, multi.rho, multi.isc, multi.lam, 0)
        t_one = time.time() - tt

        allres[name] = dict(
            best_single=dict(single.drop("mse").to_dict(), val_mse=float(single.mse)),
            best_multi=dict(multi.drop("mse").to_dict(), val_mse=float(multi.mse)),
            point=pt, dm=dm, intervals=iv, ens_size=abl, gamma=gam,
            seedwise=seedwise, variants=var_mse, sec_per_member=t_one, total_sec=time.time() - t0,
            n=dict(train=idx["tr"][1], val=v1 - v0, test=t1_ - t0_))
        print(name, "done in %.0fs" % (time.time() - t0), flush=True)
        with open(os.path.join(A.out, "results.json"), "w") as f:
            json.dump(allres, f, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else float(o))


if __name__ == "__main__":
    main()
