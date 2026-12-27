"""Aggregation rules over integer-coded answers, vectorised across items.

Answers are coded per item: MCQ letters -> 0..9; GSM8K numbers -> codes of the distinct values given
by the agents for that item. Code -1 = no answer (abstain). gold[n] = code of the right answer, or -2 if
no agent gave it (then no rule can be correct).
"""
import numpy as np
import pandas as pd

from src.analysis.common import LETTERS

EPS = 1e-3  # tie-break weight (scores in [0,1] can never outweigh one vote)


def arrays(log: pd.DataFrame, mode: str, split: str, dataset: str, agent_ids):
    x = log[(log["mode"] == mode) & (log.split == split) & (log.dataset == dataset) & log.agent_id.isin(agent_ids)]
    if x.empty:
        return None
    piv = lambda c: x.pivot(index="item_id", columns="agent_id", values=c)[list(agent_ids)]  # noqa: E731
    pred, corr = piv("pred"), piv("correct")
    keep = pred.notna().any(axis=1) | corr.notna().all(axis=1)
    pred, corr = pred[keep], corr[keep].fillna(False).astype(bool)
    N, A = pred.shape
    items = pred.index.to_numpy()
    if dataset == "gsm8k":
        O = A
        codes = np.full((N, A), -1)
        for n, row in enumerate(pred.to_numpy()):
            vals = {}
            for a, v in enumerate(row):
                if not pd.isna(v):
                    codes[n, a] = vals.setdefault(v, len(vals))
    else:
        O = len(LETTERS)
        lut = {L: i for i, L in enumerate(LETTERS)}
        codes = np.vectorize(lambda v: lut.get(v, -1) if isinstance(v, str) else -1)(pred.to_numpy().astype(object))
    c = corr.to_numpy()
    gold = np.full(N, -2)
    has = c.any(axis=1)
    gold[has] = codes[has, c[has].argmax(axis=1)]
    nopt = x.groupby("item_id").n_options.first().reindex(items).to_numpy()
    out = dict(items=items, agents=list(agent_ids), codes=codes, gold=gold, correct=c, O=O, n_options=nopt)
    conf = piv("implicit_conf").reindex(items)
    out["conf"] = conf.to_numpy(dtype=float)
    if mode == "direct":
        pr = piv("option_probs").reindex(items).to_numpy()
        P = np.full((N, A, O), -np.inf)
        for n in range(N):
            for a in range(A):
                v = pr[n, a]
                P[n, a, :len(v)] = v
        out["probs"] = P
        valid = np.isfinite(P)
        # precomputed per-agent Borda points and pairwise preferences
        out["borda"] = np.where(valid, (P[:, :, :, None] > P[:, :, None, :]).sum(-1), 0)
        out["pref"] = P[:, :, :, None] > P[:, :, None, :]
        out["approve"] = valid & (P >= 1.0 / nopt[:, None, None])
    return out


def plurality(D, S, weights=None, tb=None):
    """Weighted plurality over committee S (indices). tb: (N,A) tie-break score in [0,1]."""
    cs = D["codes"][:, S]
    oh = cs[:, :, None] == np.arange(D["O"])[None, None, :]
    w = np.ones(len(S)) if weights is None else np.asarray(weights)[S]
    score = (oh * w[None, :, None]).sum(1)
    if tb is not None:
        t = np.nan_to_num(tb[:, S], nan=0.0)
        score = score + EPS * (oh * t[:, :, None]).max(1)
    score = np.where(oh.any(1), score, -np.inf)
    win = score.argmax(1)
    win[~np.isfinite(score.max(1))] = -1
    return win


def borda(D, S):
    s = D["borda"][:, S].sum(1).astype(float)
    lp = np.where(np.isfinite(D["probs"][:, S]), D["probs"][:, S], 0).sum(1)
    s = s + EPS * lp / len(S)
    return np.where(np.isfinite(D["probs"][:, 0]), s, -np.inf).argmax(1)


def copeland(D, S):
    M = D["pref"][:, S].sum(1)  # (N,O,O): voters preferring o over o'
    sc = (M > M.transpose(0, 2, 1)).sum(-1) - (M < M.transpose(0, 2, 1)).sum(-1)
    valid = np.isfinite(D["probs"][:, 0])
    b = D["borda"][:, S].sum(1)
    s = sc + EPS * b / (b.max(1, keepdims=True) + 1)
    return np.where(valid, s, -np.inf).argmax(1)


def approval(D, S):
    s = D["approve"][:, S].sum(1).astype(float)
    p = np.where(np.isfinite(D["probs"][:, S]), D["probs"][:, S], 0).sum(1)
    s = s + EPS * p / len(S)
    return np.where(np.isfinite(D["probs"][:, 0]), s, -np.inf).argmax(1)


def linear_pool(D, S):
    P = D["probs"][:, S]
    m = np.where(np.isfinite(P), P, 0).mean(1)
    return np.where(np.isfinite(P[:, 0]), m, -np.inf).argmax(1)


def log_pool(D, S):
    P = D["probs"][:, S]
    L = np.where(np.isfinite(P), np.log(np.clip(P, 1e-12, 1)), 0).sum(1)
    return np.where(np.isfinite(P[:, 0]), L, -np.inf).argmax(1)


def np_weights(acc_calib: np.ndarray, m: np.ndarray):
    """Nitzan–Paroush: w_i = log((m-1) p_i / (1-p_i)). m = number of options (median per dataset)."""
    p = np.clip(acc_calib, 0.01, 0.99)
    return np.log((m - 1) * p / (1 - p))


def acc(D, win, idx=None):
    ok = (win == D["gold"]) & (win >= 0)
    return ok.mean() if idx is None else ok[idx].mean()


def poisson_binomial_majority(p: np.ndarray) -> float:
    """P(#correct > k/2) for independent voters with accuracies p."""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for pi in p:
        dist[1:] = dist[1:] * (1 - pi) + dist[:-1] * pi
        dist[0] *= (1 - pi)
    k = len(p)
    return float(dist[np.arange(k + 1) > k / 2].sum())
