"""Early offline check (extra): judge-adviser asymmetry and confidence-gated advising for qwen3-8b, CoT mode.

Uses existing data only: round 0 = greedy CoT of the 5 debaters, round 1 = debate answers, SC chains.
  rescue  R  = P(some adviser correct | judge wrong)
  alpha      = P(judge correct after advice | judge wrong before)
  beta       = P(judge wrong after advice  | judge right before)
Gated advising: judge answers; if its gate fires, the 4 advisers answer and the judge re-answers.
Gates (thresholds picked on calib): conf (judge's mean token probability), sc1 (disagreement with one
sampled chain of the judge, costs one chain). Energy = judge + [gate cost] + gated*(advisers r0 + judge r1).
Outputs: results/extra/offline_asymmetry.csv, offline_gated.csv, offline_gated_tests.csv
Usage: python -m src.analysis.offline_advising_check
"""
import numpy as np
import pandas as pd

from src.analysis.common import ROOT, boot, load_log, table
from src.collect.run_debate import DEBATERS
from src.common.energy import idle_power_w, load_power, read_parts, window_energy

J = "qwen3-8b"


def rnd1():
    raw = ROOT / "data/raw/debate"
    p = load_power(); pi = idle_power_w(raw, p)
    b = read_parts(raw / "blocks")
    r = [window_energy(p, x.t_start, x.t_end, pi) for x in b.itertuples()]
    b["E"], b["ok"] = [x[0] for x in r], [x[2] for x in r]
    d = pd.concat([read_parts(raw / a) for a in DEBATERS], ignore_index=True)
    bb = b.set_index("block_id")
    sh = d.latency_s / d.groupby("block_id").latency_s.transform("sum")
    d["E"] = d.block_id.map(bb.E) * sh
    return d


def sc():
    raw = ROOT / "data/raw/sc"
    p = load_power(); pi = idle_power_w(raw, p)
    b = read_parts(raw / "blocks")
    r = [window_energy(p, x.t_start, x.t_end, pi) for x in b.itertuples()]
    b["E"] = [x[0] for x in r]
    s = read_parts(raw / J)
    s["E"] = s.block_id.map(b.set_index("block_id").E) * s.latency_s / s.groupby("block_id").latency_s.transform("sum")
    return s[s["sample"] == 1].set_index("item_id")


def main():
    log = load_log()
    c = log[log["mode"] == "cot"]
    d = rnd1()
    piv = lambda df, v: df.pivot(index="item_id", columns="agent_id", values=v)  # noqa: E731
    ok0, E0 = piv(c[c.agent_id.isin(DEBATERS)], "correct").astype(float), piv(c[c.agent_id.isin(DEBATERS)], "E_answer")
    pr0 = piv(c[c.agent_id.isin(DEBATERS)], "pred")
    ok1, E1 = piv(d, "correct").astype(float), piv(d, "E")
    conf = c[c.agent_id == J].set_index("item_id").implicit_conf
    s1 = sc()
    meta = c.drop_duplicates("item_id").set_index("item_id")[["split", "dataset"]]
    X = meta.join(pd.DataFrame({"j0": ok0[J], "j1": ok1[J], "Ej0": E0[J], "Ej1": E1[J], "conf": conf,
                                "Eadv": E0.drop(columns=J).sum(1), "rescue": ok0.drop(columns=J).max(1),
                                "p0": pr0[J].astype(str), "s1": s1.pred.astype(str), "Es1": s1.E}))
    X = X.dropna(subset=["j0", "j1", "Ej1"])
    X["dis"] = (X.p0 != X.s1).astype(float)
    rows = []
    for sp in ["calib", "test"]:
        x = X[X.split == sp]
        w, r = x[x.j0 == 0], x[x.j0 == 1]
        rows.append(dict(split=sp, judge_acc=x.j0.mean(), advised_acc=x.j1.mean(), R=w.rescue.mean(),
                         alpha=w.j1.mean(), alpha_given_rescue=w[w.rescue == 1].j1.mean(), beta=1 - r.j1.mean(),
                         gain_identity=len(w) / len(x) * w.j1.mean() - len(r) / len(x) * (1 - r.j1.mean())))
    asym = pd.DataFrame(rows); table(asym, "offline_asymmetry"); print(asym.round(4).to_string(index=False))

    def run(x, gate, t):
        g = (x[gate] < t) if gate == "conf" else (x[gate] > 0.5)
        ok = np.where(g, x.j1, x.j0)
        E = x.Ej0 + (x.Es1 if gate == "dis" else 0) + g * (x.Eadv + x.Ej1)
        return ok.astype(float), E.to_numpy(float), g.mean()
    res, tests = [], []
    cal, te = X[X.split == "calib"], X[X.split == "test"]
    ts = sorted(set(np.quantile(cal.conf, np.linspace(0, 1, 41)))) + [1.01]
    for budget in [93.4, 150.7]:   # energy of SC-3 and SC-5 on test
        best = max((t for t in ts if run(cal, "conf", t)[1].mean() <= budget * cal.Ej0.mean() / te.Ej0.mean()),
                   key=lambda t: run(cal, "conf", t)[0].mean())
        for name, (ok, E, f) in {f"gated conf t={best:.3f} (budget {budget})": run(te, "conf", best),
                                 "gated sc-disagreement": run(te, "dis", 0)}.items():
            res.append(dict(method=name, acc=ok.mean(), energy_J=E.mean(), gated=f))
            for ref, rok in [("alone", te.j0.to_numpy()), ("advised always", te.j1.to_numpy())]:
                dd = ok - rok
                lo, hi = boot(lambda i: dd[i].mean(), len(dd))
                tests.append(dict(method=name, ref=ref, diff=dd.mean(), ci_lo=lo, ci_hi=hi))
    res.append(dict(method="advised always", acc=te.j1.mean(), energy_J=(te.Ej0 + te.Eadv + te.Ej1).mean(), gated=1))
    res.append(dict(method="alone", acc=te.j0.mean(), energy_J=te.Ej0.mean(), gated=0))
    r, t = pd.DataFrame(res).drop_duplicates("method"), pd.DataFrame(tests).drop_duplicates()
    table(r, "offline_gated"); table(t, "offline_gated_tests")
    print(r.round(3).to_string(index=False)); print(t.round(4).to_string(index=False))
    print(te.groupby("dataset")[["j0", "j1", "rescue"]].mean().round(3))


if __name__ == "__main__":
    main()
