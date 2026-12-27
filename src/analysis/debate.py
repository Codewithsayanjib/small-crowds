"""One-round debate.

Debate answer = plurality of the 5 debaters' round-1 answers (ties -> debater listed first, i.e. strongest
family representative). Energy = round-0 CoT energy of the 5 debaters (log) + measured round-1 energy.
Compared on the CoT test split with: the same 5 agents voting without debate (round 0), qwen3-8b alone,
the 11-agent plurality vote, escalation and self-consistency, paired bootstrap over items.

Outputs: debate.csv, debate_tests.csv, debate_agents.csv
Usage: python -m src.analysis.debate
"""
import argparse

import numpy as np
import pandas as pd

from src.analysis.common import ROOT, boot, load_log, table, table_path
from src.analysis.self_consistency import vote
from src.collect.run_debate import DEBATERS
from src.common.energy import idle_power_w, load_power, read_parts, window_energy


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    raw = ROOT / "data/raw/debate"
    p = load_power()
    pi = idle_power_w(raw, p)
    b = read_parts(raw / "blocks")
    res = [window_energy(p, r.t_start, r.t_end, pi) for r in b.itertuples()]
    b["energy_J"], b["energy_ok"] = [r[0] for r in res], [r[2] for r in res]
    print(f"debate: {len(b)} blocks, energy_ok {b.energy_ok.mean():.1%}, idle {pi:.3f} W")
    d = pd.concat([read_parts(raw / a) for a in DEBATERS], ignore_index=True)
    bb = b.set_index("block_id")
    share = d.latency_s / d.groupby("block_id").latency_s.transform("sum")
    d["E"] = np.where(d.block_id.map(bb.energy_ok).fillna(False).astype(bool),
                      d.block_id.map(bb.energy_J) * share, np.nan)

    log = load_log()
    items = pd.read_parquet(ROOT / "data/processed/items.parquet").set_index("item_id")
    c = log[(log["mode"] == "cot") & (log.split == "test")]
    order = np.sort(c.item_id.unique())
    it = items.loc[order]

    def num(x, gsm):
        if x is None or pd.isna(x):
            return None
        if not gsm:
            return x
        try:
            return repr(float(x))
        except (TypeError, ValueError):
            return None

    gsm = (it.task_type == "gsm8k").to_numpy()
    P0 = c[c.agent_id.isin(DEBATERS)].pivot(index="item_id", columns="agent_id", values="pred").reindex(order)[DEBATERS]
    E0 = c[c.agent_id.isin(DEBATERS)].pivot(index="item_id", columns="agent_id", values="E_answer").reindex(order)[DEBATERS]
    P1 = d.pivot(index="item_id", columns="agent_id", values="pred").reindex(order)[DEBATERS]
    E1 = d.pivot(index="item_id", columns="agent_id", values="E").reindex(order)[DEBATERS]

    def score(preds):
        out = []
        for i, row in enumerate(preds):
            w = vote([num(x, gsm[i]) for x in row])
            r = it.iloc[i]
            if w is None:
                out.append(0.0)
            elif gsm[i]:
                out.append(float(abs(float(w) - r.gold_number) < 1e-6))
            else:
                out.append(float(w == r.gold_letter))
        return np.array(out)

    ok0 = score(P0.to_numpy(object))
    ok1 = score(P1.to_numpy(object))
    e0 = E0.sum(1).to_numpy()
    e1 = e0 + E1.sum(1).to_numpy()
    ag = []
    for a in DEBATERS:
        r0 = score(P0[[a]].to_numpy(object))
        r1 = score(P1[[a]].to_numpy(object))
        ag.append(dict(agent_id=a, acc_round0=r0.mean(), acc_round1=r1.mean(), change=r1.mean() - r0.mean(),
                       E_round1_J=np.nanmean(E1[a]),
                       switched=(P1[a].astype(str) != P0[a].astype(str)).mean()))
    agd = pd.DataFrame(ag)
    table(agd, "debate_agents")

    # references, item-aligned
    allA = sorted(log.agent_id.unique())
    from src.analysis.casa import baselines, build
    from src.analysis import vote_rules as V
    t_esc = float(pd.read_csv(table_path("escalation_selected")).set_index("mode").t_selected_on_calib["cot"])
    parts = build(log, "cot", "test", allA)
    bo = np.concatenate([P["T"]["items"] for P in parts])
    ok8, E8, okX, EX = baselines(log, "cot", "test", allA, t_esc)
    okV = np.concatenate([(V.plurality(P["T"], list(range(len(allA))), tb=P["T"]["conf"]) == P["T"]["gold"])
                          for P in parts]).astype(float)
    EV = np.concatenate([P["E"].sum(1) for P in parts])
    pos = pd.Series(np.arange(len(bo)), index=bo).reindex(order).to_numpy()
    assert not np.isnan(pos.astype(float)).any()
    refs = {"qwen3-8b alone": (ok8[pos], E8[pos]), "11-agent plurality": (okV[pos], EV[pos]),
            "escalation (X2)": (okX[pos], EX[pos]), "5 debaters, vote without debate": (ok0, e0)}
    rows = [dict(method="debate (1 round, 5 agents)", acc=ok1.mean(), energy_J=np.nanmean(e1), n_items=len(ok1))]
    rows += [dict(method=k, acc=v[0].mean(), energy_J=np.nanmean(v[1]), n_items=len(v[0])) for k, v in refs.items()]
    tests = []
    for k, (ok, E) in refs.items():
        dd = ok1 - ok
        lo, hi = boot(lambda i: dd[i].mean(), len(dd))
        tests.append(dict(method="debate", reference=k, diff=dd.mean(), ci_lo=lo, ci_hi=hi,
                          energy_ratio=np.nanmean(e1) / np.nanmean(E)))
    o, t = pd.DataFrame(rows), pd.DataFrame(tests)
    table(o, "debate")
    table(t, "debate_tests")
    pd.set_option("display.width", 200)
    print(agd.round(4).to_string(index=False))
    print(o.round(4).to_string(index=False))
    print(t.round(4).to_string(index=False))
    for ds in ["mmlu_pro", "arc_challenge", "gsm8k"]:
        m = (it.dataset == ds).to_numpy()
        print(ds, f"debate {ok1[m].mean():.4f}  no-debate vote {ok0[m].mean():.4f}  8b {refs['qwen3-8b alone'][0][m].mean():.4f}")


if __name__ == "__main__":
    main()
