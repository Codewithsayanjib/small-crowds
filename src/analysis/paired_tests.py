"""Paired comparisons on the CoT test split (all with the weighted vote as an extra reference).

Outputs: cot_paired_tests.csv, escalation_by_dataset.csv
Usage: python -m src.analysis.paired_tests
"""
import argparse

import numpy as np
import pandas as pd

from src.analysis import vote_rules as V
from src.analysis.common import ROOT, agents, boot, load_log, table
from src.analysis.escalation import SETS, escalate_arrays, policy
from src.analysis.self_consistency import sc_energy, vote
from src.collect.run_debate import DEBATERS
from src.common.energy import load_power, read_parts


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    te = escalate_arrays(log, order, "cot", "test")
    iid, plu = [], []
    for ds in dict(SETS)["cot"]:
        T = V.arrays(log, "cot", "test", ds, order)
        iid += list(T["items"])
        # ties: confidence where the agents have one, calibration accuracy otherwise (same rule as voting.py)
        p_c = V.arrays(log, "cot", "calib", ds, order)["correct"].mean(0)
        tb = T["conf"] if np.isfinite(T["conf"]).any() else np.broadcast_to(p_c, T["correct"].shape)
        ok = V.plurality(T, list(range(len(order))), tb=tb) == T["gold"]
        plu += list(ok)
        if ds == "gsm8k":
            te.loc[te.dataset == ds, "vote_ok"] = ok
    esc_ok, esc_E, _ = policy(te, 0.0)
    r = pd.DataFrame(dict(dataset=te.dataset.to_numpy(), alone=te.ok_top.to_numpy(float), np_vote=te.vote_ok.to_numpy(float),
                          plurality=np.array(plu, float), escalation=esc_ok, nan_conf=te.conf.isna().to_numpy()), index=iid)
    items = pd.read_parquet(ROOT / "data/processed/items.parquet").set_index("item_id").loc[iid]
    gsm = (items.task_type == "gsm8k").to_numpy()

    def num(x, g):
        if x is None or pd.isna(x):
            return None
        if not g:
            return x
        try:
            return repr(float(x))
        except (TypeError, ValueError):
            return None

    def score(P):
        out = []
        for i, row in enumerate(P):
            w = vote([num(x, gsm[i]) for x in row])
            it = items.iloc[i]
            out.append(0.0 if w is None else float(abs(float(w) - it.gold_number) < 1e-6) if gsm[i]
                       else float(w == it.gold_letter))
        return np.array(out)

    c = log[(log["mode"] == "cot") & (log.split == "test")]
    g0 = c.pivot(index="item_id", columns="agent_id", values="pred").reindex(iid)
    s = sc_energy(load_power())
    s = s[s.agent_id == "qwen3-8b"].pivot(index="item_id", columns="sample", values="pred").reindex(iid)
    for n in (3, 5):
        r[f"sc{n}"] = score(np.column_stack([g0["qwen3-8b"]] + [s[j] for j in range(1, n)]))
    d = pd.concat([read_parts(ROOT / "data/raw/debate" / a) for a in DEBATERS], ignore_index=True)
    P1 = d.pivot(index="item_id", columns="agent_id", values="pred").reindex(iid)[DEBATERS]
    r["debate"], r["advised"] = score(P1.to_numpy(object)), score(P1[["qwen3-8b"]].to_numpy(object))
    r["five"] = score(g0[DEBATERS].to_numpy(object))
    M = [k for k in r.columns if k not in ("dataset", "nan_conf")]
    rows = []
    for a, b in [(a, b) for a in M for b in M if a != b]:
        x = (r[a] - r[b]).to_numpy()
        lo, hi = boot(lambda i: x[i].mean(), len(x))
        rows.append(dict(a=a, b=b, acc_a=r[a].mean(), acc_b=r[b].mean(), diff=x.mean(), ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    table(out, "cot_paired_tests")
    print("escalation energy", esc_E.mean())
    by = r.groupby("dataset")[M + ["nan_conf"]].mean()
    table(by.reset_index(), "escalation_by_dataset")
    print(by.round(4).to_string())
    pick = out[out.b.isin(["alone", "np_vote", "plurality", "escalation", "sc5"])]
    print((pick.set_index(["b", "a"])[["diff", "ci_lo", "ci_hi"]] * 100).round(2).sort_index().to_string())
    for m in ("direct", "cot"):
        e = log[(log["mode"] == m) & (log.split == "test")]
        print(m, e.item_id.nunique(), e.dataset.unique())
    # weighted vote against the best agent, direct mode, pooled
    de = escalate_arrays(log, order, "direct", "test")
    x = (de.vote_ok.astype(float) - de.ok_top).to_numpy()
    print("direct NP - alone", x.mean(), boot(lambda i: x[i].mean(), len(x)))


if __name__ == "__main__":
    main()
