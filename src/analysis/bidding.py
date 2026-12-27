"""Verbal bids as confidence (RQ3).

A bid is paired with the correctness of the answer in each mode: direct mode (MCQ items) and CoT mode
(the CoT subset, including GSM8K). Recalibration: per agent x mode isotonic regression bid -> P(correct),
fitted on the calib split only, applied to both splits (calib = in-sample, used only by theory.py).

Outputs: calibration.csv, bidding_tests.csv, delegation.csv,
data/processed/recal.parquet (raw + recalibrated scores, reused by mechanisms/theory/router).

Usage: python -m src.analysis.bidding
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression

from src.analysis.common import agents, boot, holm, load_log, proc_dir, table, tie_expect

SCORES = {"bid_neutral": "p_bid", "bid_incentive": "p_inc", "implicit_conf": "p_imp"}


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    m = np.isfinite(p)
    p, y = p[m], y[m]
    if len(p) == 0:
        return np.nan
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    m = np.isfinite(p)
    return float(np.mean((p[m] - y[m]) ** 2)) if m.any() else np.nan


def recalibrate(log):
    out = []
    for (aid, mode), g in log.groupby(["agent_id", "mode"]):
        g = g.copy()
        res = g[["agent_id", "item_id", "mode", "split", "dataset", "correct"]].copy()
        for col, nm in SCORES.items():
            raw = g[col].to_numpy(float) / (100.0 if col.startswith("bid") else 1.0)
            res[nm + "_raw"] = raw
            cal = (g.split == "calib").to_numpy() & np.isfinite(raw)
            if cal.sum() >= 10:
                iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw[cal], g.correct.to_numpy(float)[cal])
                rec = np.where(np.isfinite(raw), iso.predict(np.nan_to_num(raw)), np.nan)
            else:
                rec = np.full(len(raw), np.nan)
            res[nm + "_recal"] = rec
        out.append(res)
    return pd.concat(out, ignore_index=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    log = load_log()
    ag = agents(log).set_index("agent_id")
    rc = recalibrate(log)
    rc.to_parquet(proc_dir() / "recal.parquet", index=False)
    test = rc[rc.split == "test"]

    cal = []
    for (aid, mode), g in test.groupby(["agent_id", "mode"]):
        y = g.correct.to_numpy(float)
        for nm in ["p_bid", "p_inc", "p_imp"]:
            for kind in ["raw", "recal"]:
                p = g[f"{nm}_{kind}"].to_numpy(float)
                if not np.isfinite(p).any():
                    continue
                cal.append(dict(agent_id=aid, mode=mode, score=nm, kind=kind, ece=ece(p, y), brier=brier(p, y),
                                mean_score=np.nanmean(p), acc=y.mean(), overconf=np.nanmean(p) - y.mean(),
                                n=int(np.isfinite(p).sum()), params_b=ag.params_b[aid]))
    cal = pd.DataFrame(cal)
    table(cal, "calibration")

    tests = []
    for mode in ["direct", "cot"]:
        c = cal[(cal["mode"] == mode) & (cal.score == "p_bid") & (cal.kind == "raw")]
        if len(c) >= 3:
            r = stats.spearmanr(np.log(c.params_b), c.ece)
            tests.append(dict(hypothesis="H3a", mode=mode, stat="Spearman(ECE neutral bid, log params)", value=r.statistic,
                              p=r.pvalue, ci_lo=np.nan, ci_hi=np.nan,
                              note=f"mean overconfidence {c.overconf.mean():.3f}; {int((c.overconf > 0).sum())}/{len(c)} agents overconfident; "
                                   "supported if rho < 0 and overconfidence > 0"))
    # H3b: incentive - neutral, paired per agent, one bid pair per item (bids do not depend on mode)
    bids = log[log.split == "test"].drop_duplicates(["agent_id", "item_id"])
    rows = []
    for aid, g in bids.groupby("agent_id"):
        d = (g.bid_incentive - g.bid_neutral).dropna().to_numpy()
        nz = d[d != 0]
        p = stats.wilcoxon(nz, alternative="greater").pvalue if len(nz) >= 10 else np.nan
        lo, hi = boot(lambda idx: d[idx].mean(), len(d))
        rows.append(dict(agent_id=aid, mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p=p, n=len(d), n_nonzero=len(nz)))
    h3b = pd.DataFrame(rows)
    h3b["p_holm"] = holm(h3b.p.fillna(1.0))
    for r in h3b.itertuples():
        tests.append(dict(hypothesis="H3b", mode="-", stat=f"{r.agent_id}: mean(incentive - neutral bid)", value=r.mean_diff,
                          ci_lo=r.ci_lo, ci_hi=r.ci_hi, p=r.p_holm, note=f"Wilcoxon one-sided, Holm; n={r.n}, nonzero={r.n_nonzero}"))

    # H3c: delegation by argmax bid (exact expectation over ties)
    dl = []
    for mode, g in test.groupby("mode"):
        y = g.pivot(index="item_id", columns="agent_id", values="correct").astype(float)
        sc = {k: g.pivot(index="item_id", columns="agent_id", values=f"p_bid_{k}")[y.columns] for k in ["raw", "recal"]}
        sc["incentive_raw"] = g.pivot(index="item_id", columns="agent_id", values="p_inc_raw")[y.columns]
        Y = y.to_numpy()
        res = {k: tie_expect(v.to_numpy(), Y) for k, v in sc.items()}
        orc = Y.max(axis=1)
        best = Y.mean(0).argmax()
        for k, v in res.items():
            dl.append(dict(mode=mode, mechanism=f"delegate_{k}", acc=v.mean(), n_items=len(v)))
        dl.append(dict(mode=mode, mechanism="oracle", acc=orc.mean(), n_items=len(orc)))
        dl.append(dict(mode=mode, mechanism=f"best_single({y.columns[best]})", acc=Y[:, best].mean(), n_items=len(orc)))
        raw, rec = res["raw"], res["recal"]

        def gapf(idx):
            den = orc[idx].mean() - raw[idx].mean()
            return (rec[idx].mean() - raw[idx].mean()) / den if den > 0 else np.nan

        v = gapf(np.arange(len(raw)))
        lo, hi = boot(gapf, len(raw))
        tests.append(dict(hypothesis="H3c", mode=mode, stat="gap recovered (recal - raw)/(oracle - raw)", value=v,
                          ci_lo=lo, ci_hi=hi, p=np.nan, note="supported if >= 0.5"))
    table(pd.DataFrame(dl), "delegation")
    table(pd.DataFrame(tests), "bidding_tests")



if __name__ == "__main__":
    main()
