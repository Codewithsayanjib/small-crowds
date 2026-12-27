"""Heterogeneous-accuracy correlated plurality model.

The correlated plurality model in theory.py assumes exchangeable members (one mean accuracy, one mean
correlation). Here each member keeps its own calibration accuracy p_i, and correctness is linked by a
Gaussian copula: agent i is correct iff Z_i < Phi^-1(p_i), Z ~ N(0, R). Two variants of R:
  equi : all off-diagonal entries = mean pairwise tetrachoric correlation of the members (calib)
  full : the members' pairwise tetrachoric correlations (calib), projected to the nearest PSD matrix
Wrong votes are placed exactly as in the exchangeable model (Polya urn with calib wrong-agreement w).
All parameters come from the calibration split; accuracy is evaluated on the test split.

Outputs: member_accuracy_predictions.csv, member_accuracy_summary.csv
Usage: python -m src.analysis.member_accuracy_model
"""
import argparse

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.analysis import vote_rules as V
from src.analysis.common import SEED, agents, load_log, proc_dir, table, table_path
from src.analysis.committee_model import wrong_agreement

N_MC = 20000


def tetrachoric(a, b):
    """a, b: boolean correctness vectors. Latent correlation matching P(both correct)."""
    pa, pb, pab = a.mean(), b.mean(), (a & b).mean()
    pa, pb = np.clip([pa, pb], 1e-3, 1 - 1e-3)
    ta, tb = stats.norm.ppf(pa), stats.norm.ppf(pb)

    def f(r):
        return stats.multivariate_normal(cov=[[1, r], [r, 1]]).cdf([ta, tb]) - pab
    lo, hi = f(-0.99), f(0.99)
    if lo > 0:
        return -0.99
    if hi < 0:
        return 0.99
    return optimize.brentq(f, -0.99, 0.99, xtol=1e-4)


def near_psd(R):
    w, Q = np.linalg.eigh(R)
    R2 = Q @ np.diag(np.maximum(w, 1e-4)) @ Q.T
    d = np.sqrt(np.diag(R2))
    return R2 / np.outer(d, d)


def urn_win(C, nw, w, K, rng):
    """P(correct wins plurality) per draw given #correct C and #wrong nw; Polya urn over wrong options."""
    N, k = len(C), int(C.max() + nw.max()) if len(C) else 0
    if np.isinf(K):
        theta = 1.0 / max(w, 1e-6) - 1.0
    else:
        alpha = (1 - w) / (w * K - 1) if w * K > 1 else 1e6
    counts = np.zeros((N, max(k, 1)), int)
    used = np.zeros(N, int)
    for s in range(int(nw.max()) if N else 0):
        act = nw > s
        if np.isinf(K):
            wts = counts.astype(float)
            new = np.full(N, theta)
        else:
            wts = np.where(np.arange(counts.shape[1])[None, :] < used[:, None], counts + alpha, 0.0)
            new = np.maximum(K - used, 0) * alpha
        u = rng.random(N) * (wts.sum(1) + new)
        j = (np.cumsum(wts, 1) < u[:, None]).sum(1)
        is_new = j >= used
        j = np.where(is_new, used, j)
        r = np.where(act)[0]
        counts[r, np.minimum(j[r], counts.shape[1] - 1)] += 1
        used = used + (act & is_new)
    mx = counts.max(1)
    ties = (counts == mx[:, None]).sum(1)
    win = np.where(C > mx, 1.0, np.where(C == mx, 1.0 / (1 + ties), 0.0))
    win[C == 0] = 0.0
    return win.mean()


def predict(p, R, w, K, seed=SEED):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(R)
    Z = rng.standard_normal((N_MC, len(p))) @ L.T
    ok = Z < stats.norm.ppf(np.clip(p, 1e-4, 1 - 1e-4))[None, :]
    C = ok.sum(1)
    return urn_win(C, len(p) - C, w, K, rng)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    idx = {a: i for i, a in enumerate(order)}
    com = pd.read_parquet(proc_dir() / "committees.parquet")
    com = com[com.rule == "plurality"].copy()
    prev = pd.read_csv(table_path("committee_predictions_basic"))
    com = com.merge(prev[["mode", "dataset", "members", "pred_plurality_corr"]], on=["mode", "dataset", "members"])

    cell = {}
    for (mode, ds), _ in com.groupby(["mode", "dataset"]):
        D = V.arrays(log, mode, "calib", ds, order)
        ok = D["correct"].astype(bool)
        A = len(order)
        T = np.eye(A)
        for i in range(A):
            for j in range(i + 1, A):
                T[i, j] = T[j, i] = tetrachoric(ok[:, i], ok[:, j])
        cell[(mode, ds)] = dict(p=ok.mean(0), T=T, wa=wrong_agreement(log, mode, ds, order))
        print(f"{mode} {ds}: mean tetrachoric {T[np.triu_indices(A, 1)].mean():.3f}", flush=True)

    pe, pf = [], []
    for r in com.itertuples():
        c = cell[(r.mode, r.dataset)]
        S = [idx[m] for m in r.members.split("|")]
        same, both, K = c["wa"]
        sub = np.ix_(S, S)
        w = same[sub].sum() / both[sub].sum() if both[sub].sum() > 0 else (0.0 if np.isinf(K) else 1.0 / K)
        p = c["p"][S]
        Ts = c["T"][sub]
        m = Ts[np.triu_indices(len(S), 1)].mean()
        Re = np.full((len(S), len(S)), m)
        np.fill_diagonal(Re, 1.0)
        pe.append(predict(p, near_psd(Re), w, K))
        pf.append(predict(p, near_psd(Ts), w, K))
    com["pred_hetero_equi"], com["pred_hetero_full"] = pe, pf
    table(com[["mode", "dataset", "k", "members", "acc", "pred_independent", "pred_plurality_corr",
               "pred_hetero_equi", "pred_hetero_full"]], "member_accuracy_predictions")

    rows = []
    for (mode, grp), g in [((m, "all"), x) for m, x in com.groupby("mode")] + \
                          [((m, d), x) for (m, d), x in com.groupby(["mode", "dataset"])]:
        for name, col in [("independent (Condorcet)", "pred_independent"),
                          ("correlated plurality, exchangeable", "pred_plurality_corr"),
                          ("correlated plurality, heterogeneous p, equicorrelated", "pred_hetero_equi"),
                          ("correlated plurality, heterogeneous p, full correlation", "pred_hetero_full")]:
            e = g[col] - g.acc
            rows.append(dict(mode=mode, dataset=grp, model=name, mae=e.abs().mean(), bias=e.mean(),
                             r=np.corrcoef(g[col], g.acc)[0, 1], n=len(g)))
    s = pd.DataFrame(rows)
    table(s, "member_accuracy_summary")
    print(s[s.dataset == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
