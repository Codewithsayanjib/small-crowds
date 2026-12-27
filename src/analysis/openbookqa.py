"""OpenBookQA in the same format as the other benchmarks.

Outputs: openbookqa_rules.csv (all seven rules, full population), openbookqa_bids.csv (tie-split shares), openbookqa_system.csv
(bidding, escalation at the threshold chosen on the other benchmarks' calibration split),
committee_predictions.csv and committee_prediction_error.csv (all eight mode x benchmark cells).
Usage: python -m src.analysis.openbookqa
"""
import argparse

import numpy as np
import pandas as pd

from src.analysis import vote_rules as V
from src.analysis.common import ROOT, agents, boot, load_log, phi_matrix, table, table_path
from src.analysis.bid_shares import shares
from src.analysis.voting import RULES_DIRECT, winners
from src.analysis.committee_model import bb_majority, plurality_urn
from src.analysis.member_accuracy_model import near_psd, predict as hetero_predict, tetrachoric

DS = "openbookqa"
COLS = ["pred_betabinom", "pred_independent", "pred_plurality_corr", "pred_hetero_full"]


def full_population_row(T, C, K):
    """The k = 11 committee, with the same estimators as the smaller committees."""
    A = len(T["agents"])
    S = list(range(A))
    p = C["correct"].mean(0)
    phi = phi_matrix(1.0 - C["correct"].astype(float))
    rho = phi[np.triu_indices(A, 1)].mean()
    cc = C["codes"]
    wrong = (cc >= 0) & (cc != C["gold"][:, None])
    both = same = 0
    Tm = np.eye(A)
    for i in range(A):
        for j in range(i + 1, A):
            m = wrong[:, i] & wrong[:, j]
            both, same = both + m.sum(), same + (m & (cc[:, i] == cc[:, j])).sum()
            Tm[i, j] = Tm[j, i] = tetrachoric(C["correct"][:, i], C["correct"][:, j])
    w = same / both
    return dict(k=A, members="|".join(T["agents"]), acc=(V.plurality(T, S, tb=T["conf"]) == T["gold"]).mean(),
                mean_acc_calib=p.mean(), rho_calib=rho, wrong_agree_calib=w,
                pred_independent=V.poisson_binomial_majority(p), pred_betabinom=bb_majority(A, p.mean(), rho),
                pred_plurality_corr=plurality_urn(A, p.mean(), rho, w, K), pred_hetero_full=hetero_predict(p, near_psd(Tm), w, K))


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = pd.read_parquet(ROOT / "data/processed/obqa/log.parquet")
    order = agents(load_log()).agent_id.tolist()
    T, C = V.arrays(log, "direct", "test", DS, order), V.arrays(log, "direct", "calib", DS, order)
    S = list(range(len(order)))
    w = V.np_weights(C["correct"].mean(0), 4.0)
    b = order.index("qwen3-8b")
    top = T["correct"][:, b].astype(float)
    rows = []
    for r in RULES_DIRECT:
        d = (winners(T, S, r, w, T["conf"]) == T["gold"]).astype(float) - top
        lo, hi = boot(lambda i: d[i].mean(), len(d))
        rows.append(dict(rule=r, acc=(d + top).mean(), best=top.mean(), gain=d.mean(), ci_lo=lo, ci_hi=hi))
    table(pd.DataFrame(rows), "openbookqa_rules")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    x = log[log.split == "test"]
    piv = lambda c: x.pivot(index="item_id", columns="agent_id", values=c).reindex(index=T["items"], columns=order).to_numpy(float)  # noqa: E731
    Y, B, E, EB = piv("correct"), piv("bid_neutral"), piv("E_answer"), piv("E_bid_neutral") if "E_bid_neutral" in x else None
    W = shares(B)
    table(pd.DataFrame(dict(agent_id=order, acc=Y.mean(0), share=W.mean(0))), "openbookqa_bids")
    print(pd.read_csv(table_path("openbookqa_bids")).round(4).to_string(index=False))
    vote = (V.plurality(T, S, weights=w, tb=T["conf"]) == T["gold"]).astype(float)
    esc = ~(T["conf"][:, b] >= 0.8)
    d = np.where(esc, vote, top) - top
    lo, hi = boot(lambda i: d[i].mean(), len(d))
    Eesc = E[:, b] + np.where(esc, E.sum(1) - E[:, b], 0)
    sysr = pd.DataFrame([dict(bid_acc=(W * Y).sum(1).mean(), alone=top.mean(), esc_acc=(d + top).mean(), esc_gain=d.mean(),
                              ci_lo=lo, ci_hi=hi, frac=esc.mean(), E_alone=E[:, b].mean(), E_esc=Eesc.mean(), E_vote=E.sum(1).mean())])
    table(sysr, "openbookqa_system")
    print(sysr.round(4).T.to_string(), [c for c in x.columns if c.startswith("E")])

    ob = pd.read_csv(table_path("openbookqa_committees")).drop(columns="best_member_acc")
    ob = pd.concat([ob, pd.DataFrame([full_population_row(T, C, 3.0)])], ignore_index=True).assign(mode="direct", dataset=DS)
    a = pd.read_csv(table_path("committee_predictions_basic"))
    h = pd.read_csv(table_path("member_accuracy_predictions"))[["mode", "dataset", "members", "pred_hetero_full"]]
    a = a.merge(h, on=["mode", "dataset", "members"], validate="1:1")
    keep = ["mode", "dataset", "k", "members", "acc", "wrong_agree_calib"] + COLS
    al = pd.concat([a[keep], ob[keep]], ignore_index=True)
    table(al, "committee_predictions")
    out = []
    groups = [(k, g) for k, g in al.groupby(["mode", "dataset"])] + [((m, "all"), g) for m, g in al.groupby("mode")] + [(("all", "all"), al)]
    for (m, ds), g in groups:
        r = dict(mode=m, dataset=ds, n=len(g), w=g.wrong_agree_calib.mean())
        for c in COLS:
            e = 100 * (g[c] - g.acc)
            r[c + "_mae"], r[c + "_bias"], r[c + "_r"] = e.abs().mean(), e.mean(), np.corrcoef(g[c], g.acc)[0, 1]
        out.append(r)
    out = pd.DataFrame(out)
    table(out, "committee_prediction_error")
    print(out.round(2).T.to_string())


if __name__ == "__main__":
    main()
