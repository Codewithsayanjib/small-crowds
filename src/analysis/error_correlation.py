"""Error correlation between agents (RQ1). Test split, direct mode (MCQ); CoT mode reported alongside.

Outputs: error_correlation.csv (pairwise phi per dataset + pooled), error_correlation_tests.csv,
data/processed/phi_<mode>_<split>.parquet (pooled phi matrices reused by voting/theory).

Usage: python -m src.analysis.error_correlation
"""
import argparse
import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis.common import (MCQ, SEED, agents, boot, load_log, mean_offdiag, n_eff, phi_matrix,
                                 proc_dir, table, wide)

N_PERM = 10_000


def err_matrix(log, mode, split, datasets):
    w = wide(log, mode, "correct", split=split, datasets=datasets)
    w = w.dropna()
    return 1 - w.astype(float)


def save_phi(log, order):
    for mode, ds in [("direct", MCQ), ("cot", None)]:
        for split in ["calib", "test"]:
            e = err_matrix(log, mode, split, ds)
            if e.empty:
                continue
            e = e[[a for a in order if a in e.columns]]
            pd.DataFrame(phi_matrix(e.to_numpy()), index=e.columns, columns=e.columns).to_parquet(
                proc_dir() / f"phi_{mode}_{split}.parquet")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    log = load_log()
    ag = agents(log)
    order = ag.agent_id.tolist()
    fam = ag.set_index("agent_id").family
    save_phi(log, order)

    # pairwise phi per dataset and pooled
    rows = []
    mats = {}
    for mode, groups in [("direct", {**{d: [d] for d in MCQ}, "pooled": MCQ}),
                         ("cot", {"mmlu_pro": ["mmlu_pro"], "arc_challenge": ["arc_challenge"],
                                  "gsm8k": ["gsm8k"], "pooled": None})]:
        for name, ds in groups.items():
            e = err_matrix(log, mode, "test", ds)
            if e.empty:
                continue
            e = e[[a for a in order if a in e.columns]]
            m = phi_matrix(e.to_numpy())
            mats[(mode, name)] = (e.columns.tolist(), m)
            for i, j in itertools.combinations(range(len(e.columns)), 2):
                a, b = e.columns[i], e.columns[j]
                rows.append(dict(mode=mode, dataset=name, agent_a=a, agent_b=b, phi=m[i, j],
                                 same_family=fam[a] == fam[b], n_items=len(e)))
    phi = pd.DataFrame(rows)
    table(phi, "error_correlation")

    tests = []
    rng = np.random.default_rng(SEED)
    for mode in ["direct", "cot"]:
        if (mode, "pooled") not in mats:
            continue
        cols, m = mats[(mode, "pooled")]
        f = fam[cols].to_numpy()
        iu = np.triu_indices(len(cols), 1)

        def stat(labels):
            same = labels[iu[0]] == labels[iu[1]]
            v = m[iu]
            return np.nanmean(v[same]) - np.nanmean(v[~same]) if same.any() and (~same).any() else np.nan

        obs = stat(f)
        perm = np.array([stat(rng.permutation(f)) for _ in range(N_PERM)])
        p = (1 + np.sum(perm >= obs)) / (1 + np.sum(np.isfinite(perm)))
        tests.append(dict(hypothesis="H1a", mode=mode, stat="mean phi within - across family", value=obs,
                          ci_lo=np.nan, ci_hi=np.nan, p=p, note=f"permutation of family labels, {N_PERM}"))

        # H1b: 4-bit vs 8-bit pair, bootstrap CI over items
        if {"qwen3-4b", "qwen3-4b-8bit"} <= set(cols):
            e = err_matrix(log, mode, "test", MCQ if mode == "direct" else None)[["qwen3-4b", "qwen3-4b-8bit"]].to_numpy()

            def pphi(idx):
                x = e[idx]
                return np.corrcoef(x[:, 0], x[:, 1])[0, 1]

            v = pphi(np.arange(len(e)))
            lo, hi = boot(pphi, len(e))
            tests.append(dict(hypothesis="H1b", mode=mode, stat="phi(qwen3-4b, qwen3-4b-8bit)", value=v,
                              ci_lo=lo, ci_hi=hi, p=np.nan, note="supported if phi > 0.7"))

        # H1c: committees k=3,5 -> n_eff ~ #families + mean log params (standardised)
        logp = np.log(ag.set_index("agent_id").params_b[cols].to_numpy())
        for k in (3, 5):
            if len(cols) < k:
                continue
            X, y = [], []
            for S in itertools.combinations(range(len(cols)), k):
                X.append([len(set(f[list(S)])), logp[list(S)].mean()])
                y.append(n_eff(k, mean_offdiag(m, S)))
            X, y = np.array(X, float), np.array(y)
            sd = X.std(axis=0)
            if np.any(sd == 0) or y.std() == 0:
                continue
            Z = sm.add_constant((X - X.mean(0)) / sd)
            r = sm.OLS((y - y.mean()) / y.std(), Z).fit()
            for nm, ix in [("beta_families", 1), ("beta_mean_log_params", 2)]:
                tests.append(dict(hypothesis="H1c", mode=mode, stat=f"k={k} {nm}", value=r.params[ix],
                                  ci_lo=r.conf_int()[ix, 0], ci_hi=r.conf_int()[ix, 1], p=r.pvalues[ix],
                                  note=f"{len(y)} committees; R2={r.rsquared:.3f}; supported if beta_families > beta_params"))
    table(pd.DataFrame(tests), "error_correlation_tests")



if __name__ == "__main__":
    main()
