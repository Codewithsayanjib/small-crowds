"""Committee prediction models: exchangeable-correlation jury model vs observed test results.

Votes correct ~ Beta-Binomial(k, alpha, beta) with mean p_bar and intra-class correlation rho_bar,
alpha = p(1-rho)/rho, beta = (1-p)(1-rho)/rho. Predicted vote accuracy = P(#correct > k/2). With m > 2
options this is a LOWER bound for plurality (wrong votes split). p_bar and rho_bar come from the calib split.

Outputs: committee_predictions_basic.csv, committee_model_summary.csv.
Needs: committees.parquet, recal.parquet, mechanisms.csv.

Usage: python -m src.analysis.committee_model
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import vote_rules as V
from src.analysis.common import SEED, agents, load_log, mean_offdiag, phi_matrix, proc_dir, table, table_path, tie_expect, wide


def bb_majority(k, p, rho):
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    if not np.isfinite(rho) or rho <= 1e-6:
        dist = stats.binom(k, p)
    else:
        rho = min(rho, 0.999)
        dist = stats.betabinom(k, p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho)
    j = np.arange(k + 1)
    return float(dist.pmf(j)[j > k / 2].sum())


N_MC = 20000
_cache = {}


def plurality_urn(k, p, rho, w, K, seed=SEED):
    """EXTENSION : P(correct option wins plurality, random tie-break).

    #correct ~ Beta-Binomial(k; p, rho) as above; the k - C wrong votes are placed by a Polya urn over K wrong
    options with symmetric Dirichlet(alpha) prior, alpha set so that P(two wrong votes coincide) = w
    (finite K: w = (alpha+1)/(K alpha+1); K = inf: Chinese restaurant process, w = 1/(1+theta)).
    Monte Carlo with N_MC draws (common random numbers via fixed seed)."""
    key = (k, round(p, 3), round(rho, 3), round(w, 3), K)
    if key in _cache:
        return _cache[key]
    rng = np.random.default_rng(seed)
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    if np.isfinite(rho) and rho > 1e-6:
        r = min(rho, 0.999)
        pi = rng.beta(p * (1 - r) / r, (1 - p) * (1 - r) / r, N_MC)
    else:
        pi = np.full(N_MC, p)
    C = rng.binomial(k, pi)
    nw = k - C
    if np.isinf(K):
        theta = 1.0 / max(w, 1e-6) - 1.0
    else:
        alpha = (1 - w) / (w * K - 1) if w * K > 1 else 1e6  # w <= 1/K -> uniform
    counts = np.zeros((N_MC, k), int)  # counts of distinct wrong options used, in order of first use
    used = np.zeros(N_MC, int)
    for s in range(k):
        act = nw > s
        if not act.any():
            break
        n = s  # wrong votes placed so far (for active draws)
        if np.isinf(K):
            wts = counts.astype(float)
            new = np.full(N_MC, theta)
        else:
            wts = np.where(np.arange(k)[None, :] < used[:, None], counts + alpha, 0.0)
            new = np.maximum(K - used, 0) * alpha
        tot = wts.sum(1) + new
        u = rng.random(N_MC) * tot
        cum = np.cumsum(wts, 1)
        j = (cum < u[:, None]).sum(1)  # j < used -> existing option j; j == k (or >= used) -> new
        is_new = j >= used
        j = np.where(is_new, used, j)
        rows = np.where(act)[0]
        counts[rows, np.minimum(j[rows], k - 1)] += 1
        used = used + (act & is_new)
        del n
    mx = counts.max(1)
    ties = (counts == mx[:, None]).sum(1)
    win = np.where(C > mx, 1.0, np.where(C == mx, 1.0 / (1 + ties), 0.0))
    win[C == 0] = 0.0
    _cache[key] = float(win.mean())
    return _cache[key]


def wrong_agreement(log, mode, ds, order):
    """Calib: for each agent pair, (#items both wrong with the same answer, #items both wrong and answering)."""
    D = V.arrays(log, mode, "calib", ds, order)
    c, g = D["codes"], D["gold"]
    wrong = (c >= 0) & (c != g[:, None]) & (g[:, None] != -2)
    same = np.zeros((len(order),) * 2)
    both = np.zeros_like(same)
    for a in range(len(order)):
        for b in range(len(order)):
            if a != b:
                m = wrong[:, a] & wrong[:, b]
                both[a, b] = m.sum()
                same[a, b] = (m & (c[:, a] == c[:, b])).sum()
    K = np.inf if ds == "gsm8k" else float(np.median(D["n_options"])) - 1
    return same, both, K


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    com = pd.read_parquet(proc_dir() / "committees.parquet")
    com = com[com.rule == "plurality"].copy()

    # calib phi per mode x dataset
    phis = {}
    for (mode, ds), _ in com.groupby(["mode", "dataset"]):
        w = wide(log, mode, "correct", split="calib", datasets=[ds], agent_ids=order).dropna().astype(float)
        phis[(mode, ds)] = phi_matrix(1 - w.to_numpy())
    idx = {a: i for i, a in enumerate(order)}
    rho_c, pred = [], []
    for r in com.itertuples():
        S = [idx[m] for m in r.members.split("|")]
        rho = mean_offdiag(phis[(r.mode, r.dataset)], S)
        rho_c.append(rho)
        pred.append(bb_majority(r.k, r.mean_acc_calib, rho))
    com["rho_calib"], com["pred_betabinom"] = rho_c, pred

    # extension: plurality-aware models (correlated, and independent with uniformly split wrong votes)
    wa = {key: wrong_agreement(log, *key, order) for key in phis}
    w_c, pp, pi_ = [], [], []
    for r, rho in zip(com.itertuples(), rho_c):
        S = [idx[m] for m in r.members.split("|")]
        same, both, K = wa[(r.mode, r.dataset)]
        sub = np.ix_(S, S)
        w = same[sub].sum() / both[sub].sum() if both[sub].sum() > 0 else (0.0 if np.isinf(K) else 1.0 / K)
        w_c.append(w)
        pp.append(plurality_urn(r.k, r.mean_acc_calib, rho, w, K))
        pi_.append(plurality_urn(r.k, r.mean_acc_calib, 0.0, 0.0 if np.isinf(K) else 1.0 / K, K))
    com["wrong_agree_calib"], com["pred_plurality_corr"], com["pred_plurality_indep"] = w_c, pp, pi_
    table(com[["mode", "dataset", "k", "members", "acc", "mean_acc_calib", "rho_calib", "wrong_agree_calib",
               "pred_betabinom", "pred_independent", "pred_plurality_corr", "pred_plurality_indep"]],
          "committee_predictions_basic")

    summ = []
    for mode, g in com.groupby("mode"):
        for name, col in [("beta_binomial", "pred_betabinom"), ("independent", "pred_independent"),
                          ("EXT plurality, correlated (beta-binomial + Polya wrong votes)", "pred_plurality_corr"),
                          ("EXT plurality, independent (uniform wrong votes)", "pred_plurality_indep")]:
            summ.append(dict(mode=mode, quantity=f"committee plurality acc, {name} model", mae=np.mean(np.abs(g[col] - g.acc)),
                             mean_pred_minus_obs=np.mean(g[col] - g.acc), n=len(g)))

    # delegation: predicted (calib, in-sample recal) vs observed (test)
    rc = pd.read_parquet(proc_dir() / "recal.parquet")
    mech = pd.read_csv(table_path("mechanisms"))
    for mode, g in rc.groupby("mode"):
        accs = {}
        for split in ["calib", "test"]:
            x = g[g.split == split]
            y = x.pivot(index="item_id", columns="agent_id", values="correct").astype(float)
            s = x.pivot(index="item_id", columns="agent_id", values="p_bid_recal")[y.columns]
            accs[split] = tie_expect(s.to_numpy(), y.to_numpy()).mean()
        summ.append(dict(mode=mode, quantity="delegation (recal) acc", pred=accs["calib"], obs=accs["test"],
                         mae=abs(accs["calib"] - accs["test"]), n=np.nan))

        # crossover: smallest budget at which a committee (k >= 2) beats delegation
        lg = log[(log["mode"] == mode) & (log.split == "calib")]
        Eh = lg.groupby("agent_id").E_answer.mean().reindex(order)
        Eb = lg.groupby("agent_id").E_bid.mean().reindex(order).sum()
        bid_mean = g[g.split == "calib"].groupby("agent_id").p_bid_recal.mean().reindex(order)
        acc_c = lg.groupby("agent_id").correct.mean().reindex(order)
        w = wide(log, mode, "correct", split="calib", agent_ids=order).dropna().astype(float)
        phi = phi_matrix(1 - w.to_numpy())
        ranked = np.argsort(-(bid_mean.fillna(-1).to_numpy() + 1e-6 * acc_c.to_numpy()))
        pred_cross = np.nan
        for k in range(2, len(order)):
            S = ranked[:k]
            pk = bb_majority(k, acc_c.to_numpy()[S].mean(), mean_offdiag(phi, S))
            if pk > accs["calib"]:
                pred_cross = Eb + Eh.to_numpy()[S].sum()
                break
        m = mech[mech["mode"] == mode]
        d_acc = m[(m.mechanism == "delegate") & (m.param == "recal")].acc.iloc[0] if len(m) else np.nan
        c = m[(m.mechanism == "committee") & (m.param == "plurality") & (m.acc > d_acc)]
        obs_cross = c.energy_J.min() if len(c) else np.nan
        summ.append(dict(mode=mode, quantity="crossover budget J (committee beats delegation)", pred=pred_cross,
                         obs=obs_cross, mae=abs(pred_cross - obs_cross) if np.isfinite(pred_cross) and np.isfinite(obs_cross) else np.nan,
                         n=np.nan))
    table(pd.DataFrame(summ), "committee_model_summary")



if __name__ == "__main__":
    main()
