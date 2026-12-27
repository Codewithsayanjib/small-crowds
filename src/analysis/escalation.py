"""Voting without the strongest agent, and confidence-gated escalation.

1. Crowds without the top agent: do committees beat their own best member when qwen3-8b is excluded?
    Uses data/processed/committees.parquet plus the 10-agent full vote.
2. Confidence-gated escalation: answer with qwen3-8b; if its implicit confidence < t, use the NP-weighted
    vote of all 11 agents instead (energy = E_8b + sum of the other agents' E_answer when escalated).
    Sweep t; also pick t on the calib split (max accuracy subject to energy <= 2 x E_8b) and report on test.

Outputs: without_top_agent.csv, without_top_agent_summary.csv, escalation_sweep.csv, escalation_selected.csv
Usage: python -m src.analysis.escalation
"""
import argparse

import numpy as np
import pandas as pd

from src.analysis import vote_rules as V
from src.analysis.common import MCQ, agents, boot, load_log, proc_dir, table

TOP = "qwen3-8b"
SETS = [("direct", MCQ), ("cot", ["mmlu_pro", "arc_challenge", "gsm8k"])]


def x1(log, order):
    com = pd.read_parquet(proc_dir() / "committees.parquet")
    com = com[~com.members.str.contains(TOP, regex=False)]
    com = com.assign(gain=com.acc - com.best_member_acc, beats=(com.acc > com.best_member_acc))
    summ = com.groupby(["mode", "rule", "k"]).agg(n_committees=("acc", "size"), mean_gain=("gain", "mean"),
                                                  frac_beat_best_member=("beats", "mean")).reset_index()
    rest = [a for a in order if a != TOP]
    rows = []
    for mode, dss in SETS:
        for ds in dss:
            T, C = V.arrays(log, mode, "test", ds, rest), V.arrays(log, mode, "calib", ds, rest)
            acc_c, acc_t = C["correct"].mean(0), T["correct"].mean(0)
            best = int(np.argmax(acc_t))
            w = V.np_weights(acc_c, float(np.median(T["n_options"]))) if ds != "gsm8k" else None
            S = list(range(len(rest)))
            for rule, wt in [("plurality", None), ("np", w)]:
                if wt is None and rule == "np":
                    continue
                ok = V.plurality(T, S, weights=wt, tb=T["conf"]) == T["gold"]
                d = ok.astype(float) - T["correct"][:, best]
                lo, hi = boot(lambda i: d[i].mean(), len(d))
                rows.append(dict(mode=mode, dataset=ds, rule=rule, k=len(rest), acc=ok.mean(),
                                 best_member=rest[best], best_member_acc=acc_t[best], gain=d.mean(), gain_ci_lo=lo, gain_ci_hi=hi))
    table(pd.DataFrame(rows), "without_top_agent")
    table(summ, "without_top_agent_summary")


def escalate_arrays(log, order, mode, split):
    """Per item (pooled over datasets): top-agent correct/conf/E, NP-vote correct, sum E of others."""
    out = []
    for ds in dict(SETS)[mode]:
        T, C = V.arrays(log, mode, split, ds, order), V.arrays(log, mode, "calib", ds, order)
        w = V.np_weights(C["correct"].mean(0), float(np.median(T["n_options"]))) if ds != "gsm8k" else None
        vote_ok = V.plurality(T, list(range(len(order))), weights=w, tb=T["conf"]) == T["gold"]
        t = order.index(TOP)
        x = log[(log["mode"] == mode) & (log.split == split) & (log.dataset == ds)]
        E = x.pivot(index="item_id", columns="agent_id", values="E_answer").reindex(index=T["items"], columns=order).to_numpy(float)
        out.append(pd.DataFrame(dict(dataset=ds, ok_top=T["correct"][:, t], conf=T["conf"][:, t], E_top=E[:, t],
                                     vote_ok=vote_ok, E_rest=np.nansum(np.delete(E, t, axis=1), axis=1))))
    return pd.concat(out, ignore_index=True)


def policy(df, t):
    esc = ~(df.conf.to_numpy() >= t)  # NaN confidence escalates
    ok = np.where(esc, df.vote_ok, df.ok_top)
    E = df.E_top.to_numpy() + np.where(esc, df.E_rest, 0.0)
    return ok.astype(float), E, esc.mean()


def x2(log, order):
    rows, sel = [], []
    ts = np.round(np.concatenate([np.arange(0, 0.9, 0.1), np.arange(0.9, 1.0001, 0.01)]), 3)
    for mode in ["direct", "cot"]:
        if log.loc[log["mode"] == mode, "implicit_conf"].notna().sum() == 0:
            continue
        cal, te = escalate_arrays(log, order, mode, "calib"), escalate_arrays(log, order, mode, "test")
        base_te = te.ok_top.mean()
        for t in ts:
            ok, E, f = policy(te, t)
            rows.append(dict(mode=mode, threshold=t, acc=ok.mean(), energy_J=E.mean(), frac_escalated=f,
                             acc_top_alone=base_te, E_top_alone=te.E_top.mean()))
        cands = []
        for t in ts:
            ok, E, f = policy(cal, t)
            if E.mean() <= 2 * cal.E_top.mean():
                cands.append((ok.mean(), -E.mean(), t))
        t_star = max(cands)[2] if cands else 0.0
        ok, E, f = policy(te, t_star)
        d = ok - te.ok_top.to_numpy(float)
        lo, hi = boot(lambda i: d[i].mean(), len(d))
        sel.append(dict(mode=mode, t_selected_on_calib=t_star, acc=ok.mean(), acc_top_alone=base_te, gain=d.mean(),
                        gain_ci_lo=lo, gain_ci_hi=hi, energy_J=E.mean(), E_top_alone=te.E_top.mean(),
                        energy_ratio=E.mean() / te.E_top.mean(), frac_escalated=f,
                        E_full_vote=(te.E_top + te.E_rest).mean(), n_items=len(te)))
    table(pd.DataFrame(rows), "escalation_sweep")
    table(pd.DataFrame(sel), "escalation_selected")


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    x1(log, order)
    x2(log, order)


if __name__ == "__main__":
    main()
