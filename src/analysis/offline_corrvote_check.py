"""Early offline check (extra): correlation-aware weighted voting vs Nitzan-Paroush (direct mode, offline).

Rules (all weights fitted on the calibration split of each dataset, evaluated once on test):
  np        log-odds weights log((m-1)p/(1-p))
  corr_np   w = max(0, (S + lam I)^-1 lam_np) with S the phi matrix of errors; lam in {0.25, 0.5, 1, 2} picked on calib
  stack     per-agent weights learned by logistic regression on option-level vote indicators (calib)
  np_drop   NP without qwen3-4b-8bit (the near-duplicate agent)
Outputs: results/extra/offline_corrvote.csv, offline_corrvote_tests.csv
Usage: python -m src.analysis.offline_corrvote_check
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.analysis import vote_rules as V
from src.analysis.common import MCQ, ROOT, boot, load_log, table



def phi(ok):
    e = (~ok).astype(float)
    c = np.corrcoef(e.T)
    return np.nan_to_num(c)


def corr_w(C, lam):
    K = float(np.median(C["n_options"]))
    w0 = np.maximum(V.np_weights(C["correct"].mean(0), K), 0)
    S = phi(C["correct"])
    w = np.linalg.solve(S + lam * np.eye(len(S)), w0)
    return np.maximum(w, 0)


def stack_w(C):
    cs, g = C["codes"], C["gold"]
    X, y = [], []
    K = int(np.max(C["n_options"]))
    for o in range(K):
        X.append((cs == o).astype(float)); y.append(g == o)
    m = LogisticRegression(C=1.0, max_iter=2000, fit_intercept=True).fit(np.vstack(X), np.concatenate(y))
    return np.maximum(m.coef_[0], 0)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    log = load_log()
    A = sorted(log.agent_id.unique())
    rows, oks = [], {}
    lams = [0.25, 0.5, 1.0, 2.0]
    calib_score = {l: [] for l in lams}
    data = []
    for ds in MCQ:
        T, C = V.arrays(log, "direct", "test", ds, A), V.arrays(log, "direct", "calib", ds, A)
        data.append((ds, T, C))
        for l in lams:
            calib_score[l].append(V.acc(C, V.plurality(C, list(range(len(A))), corr_w(C, l), C["conf"])) * len(C["gold"]))
    lam = max(lams, key=lambda l: sum(calib_score[l]))
    print("lambda picked on calib:", lam, {l: round(sum(v), 1) for l, v in calib_score.items()})
    for ds, T, C in data:
        S = list(range(len(A)))
        K = float(np.median(C["n_options"]))
        wnp = np.maximum(V.np_weights(C["correct"].mean(0), K), 0)
        drop = [i for i, a in enumerate(A) if a != "qwen3-4b-8bit"]
        rule = {"np": V.plurality(T, S, wnp, T["conf"]),
                "corr_np": V.plurality(T, S, corr_w(C, lam), T["conf"]),
                "stack": V.plurality(T, S, stack_w(C), T["conf"]),
                "np_drop": V.plurality(T, drop, wnp, T["conf"]),
                "best": T["codes"][:, A.index("qwen3-8b")]}
        for k, win in rule.items():
            ok = (win == T["gold"]).astype(float)
            oks.setdefault(k, []).append(ok)
            rows.append(dict(dataset=ds, rule=k, acc=ok.mean(), n=len(ok)))
        print(ds, "corr weights", dict(zip(A, np.round(corr_w(C, lam) / corr_w(C, lam).max(), 2))))
    ok = {k: np.concatenate(v) for k, v in oks.items()}
    for k in ok:
        rows.append(dict(dataset="pooled", rule=k, acc=ok[k].mean(), n=len(ok[k])))
    tests = []
    for a, b in [("corr_np", "np"), ("stack", "np"), ("np_drop", "np"), ("corr_np", "best"), ("stack", "best"), ("np", "best")]:
        d = ok[a] - ok[b]
        lo, hi = boot(lambda i: d[i].mean(), len(d))
        tests.append(dict(a=a, b=b, diff=d.mean(), ci_lo=lo, ci_hi=hi))
    r, t = pd.DataFrame(rows), pd.DataFrame(tests)
    table(r, "offline_corrvote"); table(t, "offline_corrvote_tests")
    print(r.pivot(index="rule", columns="dataset", values="acc").round(4)); print(t.round(4))


if __name__ == "__main__":
    main()
