"""System-level effect of incentive framing on bid-based delegation.

Test split, each mode. Delegation = highest raw bid wins (ties split evenly). For neutral vs incentive bids:
per-agent selection share and accuracy of the delegated answer; per-agent mean inflation (incentive - neutral)
vs change in share. Paired bootstrap for system accuracy (incentive - neutral).

Outputs: bid_shares.csv, incentive_effect.csv
Usage: python -m src.analysis.bid_shares
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.common import agents, boot, load_log, table


def shares(score):
    """Tie-split selection weights (N, A); NaN bids never win unless all NaN (then uniform)."""
    s = np.where(np.isfinite(score), score, -np.inf)
    mx = s.max(1, keepdims=True)
    w = (s == mx).astype(float)
    return w / w.sum(1, keepdims=True)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    rows, sysrows = [], []
    for mode in ["direct", "cot"]:
        x = log[(log["mode"] == mode) & (log.split == "test")]
        piv = lambda c: x.pivot(index="item_id", columns="agent_id", values=c).reindex(columns=order)  # noqa: E731
        Y = piv("correct").astype(float).to_numpy()
        Bn, Bi = piv("bid_neutral").astype(float).to_numpy(), piv("bid_incentive").astype(float).to_numpy()
        Wn, Wi = shares(Bn), shares(Bi)
        okn, oki = (Wn * np.nan_to_num(Y)).sum(1), (Wi * np.nan_to_num(Y)).sum(1)
        d = oki - okn
        lo, hi = boot(lambda i: d[i].mean(), len(d))
        acc = np.nanmean(Y, 0)
        infl = np.nanmean(Bi - Bn, 0)
        dshare = Wi.mean(0) - Wn.mean(0)
        r = stats.spearmanr(infl, dshare)
        r2 = stats.spearmanr(infl, acc)
        sysrows.append(dict(mode=mode, acc_neutral=okn.mean(), acc_incentive=oki.mean(), diff=d.mean(), ci_lo=lo, ci_hi=hi,
                            spearman_inflation_vs_share_change=r[0], p_share=r[1],
                            spearman_inflation_vs_agent_acc=r2[0], p_acc=r2[1],
                            share_to_top3_acc_neutral=Wn.mean(0)[np.argsort(-acc)[:3]].sum(),
                            share_to_top3_acc_incentive=Wi.mean(0)[np.argsort(-acc)[:3]].sum(), n_items=len(d)))
        for a, ag in enumerate(order):
            rows.append(dict(mode=mode, agent_id=ag, agent_acc=acc[a], mean_inflation=infl[a],
                             share_neutral=Wn.mean(0)[a], share_incentive=Wi.mean(0)[a], share_change=dshare[a]))
    table(pd.DataFrame(rows), "bid_shares")
    table(pd.DataFrame(sysrows), "incentive_effect")


if __name__ == "__main__":
    main()
