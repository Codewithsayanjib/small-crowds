"""Committees chosen by the prediction model (extra analysis, not in the paper).

For each mode x dataset x k in {3,5,7}, choose the committee that maximises the correlated plurality model's
prediction (pred_plurality_corr in committee_predictions_basic.csv; all inputs from the calib split). Compare its TEST
plurality accuracy with: top-k agents by calib accuracy; mean over all committees (random); best single agent by
calib accuracy; test-oracle best committee (reference only). Paired bootstrap for designed - top-k and
designed - best single.

Outputs: committee_design.csv, committee_design_summary.csv
Usage: python -m src.analysis.committee_design
"""
import argparse

import numpy as np
import pandas as pd

from src.analysis import vote_rules as V
from src.analysis.common import agents, boot, load_log, table, table_path
from src.analysis.voting import setting

KS = (3, 5, 7)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    idx = {a: i for i, a in enumerate(order)}
    th = pd.read_csv(table_path("committee_predictions_basic"))
    rows = []
    for (mode, ds), g in th.groupby(["mode", "dataset"]):
        st = setting(log, mode, ds, order)
        T = st["T"]
        win = lambda S: (V.plurality(T, S, tb=st["tb"]) == T["gold"]).astype(float)  # noqa: E731
        bi = int(np.argmax(st["acc_c"]))
        ok_single = T["correct"][:, bi].astype(float)
        for k in KS:
            gk = g[g.k == k]
            if gk.empty:
                continue
            des = gk.loc[gk.pred_plurality_corr.idxmax()]
            S_des = [idx[m] for m in des.members.split("|")]
            S_top = list(np.argsort(-st["acc_c"])[:k])
            ok_des, ok_top = win(S_des), win(S_top)
            d1, d2 = ok_des - ok_top, ok_des - ok_single
            l1, h1 = boot(lambda i: d1[i].mean(), len(d1))
            l2, h2 = boot(lambda i: d2[i].mean(), len(d2))
            rows.append(dict(mode=mode, dataset=ds, k=k, designed=des.members, designed_pred=des.pred_plurality_corr,
                             designed_acc=ok_des.mean(), topk=" | ".join(order[i] for i in S_top), topk_acc=ok_top.mean(),
                             random_mean_acc=gk.acc.mean(), best_single=order[bi], best_single_acc=ok_single.mean(),
                             oracle_committee_acc=gk.acc.max(),
                             designed_rank_pct=(gk.acc < ok_des.mean()).mean(),
                             d_vs_topk=d1.mean(), d_vs_topk_lo=l1, d_vs_topk_hi=h1,
                             d_vs_single=d2.mean(), d_vs_single_lo=l2, d_vs_single_hi=h2, n_items=len(d1)))
    res = pd.DataFrame(rows)
    table(res, "committee_design")
    summ = res.groupby(["mode", "k"]).agg(designed=("designed_acc", "mean"), topk=("topk_acc", "mean"),
                                          random=("random_mean_acc", "mean"), single=("best_single_acc", "mean"),
                                          oracle=("oracle_committee_acc", "mean"), rank_pct=("designed_rank_pct", "mean"),
                                          wins_vs_topk=("d_vs_topk", lambda x: int((x > 0).sum())),
                                          n=("d_vs_topk", "size")).reset_index()
    table(summ, "committee_design_summary")


if __name__ == "__main__":
    main()
