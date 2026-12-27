"""Advising setups: test accuracy (full runs) + energy (controlled single-session benchmark).

Energy: data/raw/energy_sbs, 45 test items (15 per dataset), each call timed on its own; energy above idle.
System energy per item = every call a setup needs. SC-5 = greedy answer + 4 x the measured sampled chain.
Accuracy: 1,206 CoT test items, paired bootstrap.
Outputs: results/main/{call_energy,advising_accuracy_energy,advising_vs_sc5,energy_rounds}.csv
Usage: python -m src.analysis.advising_energy
"""
import glob

import numpy as np
import pandas as pd

from src.analysis.common import ROOT, boot, load_log, table
from src.analysis.self_consistency import vote
from src.common.energy import idle_power_w, load_power, read_parts, window_energy

J8, J4 = "qwen3-8b", "qwen3-4b-8bit"
F4 = ["gemma3-4b", "smollm3-3b", "llama3.2-3b", "phi4-mini"]
cot = lambda *a: [(x, "cot", 1) for x in a]  # noqa: E731
SYS = {"alone 8b": cot(J8), "SC-5 vote": cot(J8) + [(J8, "sc", 4)],
       "self": cot(J8) + [(J8, "sc", 4), (J8, "adv_self", 1)],
       "samefam": cot(J8, "qwen3-4b", J4) + [(J8, "adv_samefam", 1)],
       "cross2": cot(J8, "llama3.2-3b", J4) + [(J8, "adv_cross2", 1)],
       "cross4": cot(J8, *F4) + [(J8, "adv_cross4", 1)],
       "alone 4b": cot(J4), "judge4b": cot(J4, *F4) + [(J4, "adv_judge4b", 1)]}


def energy():
    raw = ROOT / "data/raw/energy_sbs"
    p = load_power()
    idle = [x for x in glob.glob(str(raw / "idle_*.parquet"))]
    print("idle files", len(idle)); pi = idle_power_w(raw, p); print(f"idle {pi:.3f} W")
    d = read_parts(raw)
    r = [window_energy(p, x.t_start, x.t_end, pi) for x in d.itertuples()]
    d["E"], d["W"], d["ok"] = zip(*r)
    print("covered", d.ok.mean(), "of", len(d)); assert d.ok.all()
    return d


def main():
    d = energy()
    table(d.groupby(["agent_id", "call"]).agg(E=("E", "mean"), W=("W", "mean"), latency=("latency_s", "mean"),
          prompt=("prompt_tokens", "mean"), gen=("gen_tokens", "mean")).reset_index(), "call_energy")
    rd = d.groupby(["agent_id", "call", "round"]).W.mean().unstack(); print(rd.round(2))
    table(rd.reset_index(), "energy_rounds")
    P = d.pivot(index="item_id", columns=["agent_id", "call"], values="E")
    L = d.pivot(index="item_id", columns=["agent_id", "call"], values="latency_s")
    ES = pd.DataFrame({k: sum(n * P[(a, c)] for a, c, n in v) for k, v in SYS.items()})
    LS = pd.DataFrame({k: sum(n * L[(a, c)] for a, c, n in v) for k, v in SYS.items()})

    log = load_log(); c = log[(log["mode"] == "cot") & (log.split == "test")]
    ids = c[c.agent_id == J8].item_id
    idx = pd.Index(ids)
    get = lambda x: x.set_index("item_id").correct.reindex(idx).astype(float)  # noqa: E731
    A = pd.DataFrame({"alone 8b": get(c[c.agent_id == J8]), "alone 4b": get(c[c.agent_id == J4])})
    for k, s in {"self": "advise/self", "samefam": "advise/samefam", "cross2": "advise/cross",
                 "cross4": f"debate/{J8}", "judge4b": "advising/judge_4b8bit"}.items():
        x = read_parts(ROOT / "data/raw" / s); assert not x.item_id.duplicated().any(), k
        A[k] = get(x)
    s = read_parts(ROOT / f"data/raw/sc/{J8}")
    g = c[c.agent_id == J8].set_index("item_id")
    ds = g.dataset.reindex(idx)

    def norm(x, z):  # gsm8k answers compared as numbers
        if x is None or pd.isna(x):
            return None
        return repr(float(x)) if z == "gsm8k" else x
    sp, sk = (s.pivot(index="item_id", columns="sample", values=v).reindex(idx) for v in ["pred", "correct"])
    ok5 = []
    for i in idx:
        v = [norm(x, ds[i]) for x in [g.pred[i], *(sp.loc[i, j] for j in [1, 2, 3, 4])]]
        k = [g.correct[i], *(sk.loc[i, j] for j in [1, 2, 3, 4])]
        w = vote(v)
        ok5.append(0.0 if w is None else float(k[v.index(w)]))
    A["SC-5 vote"] = ok5
    # control: plurality vote on exactly the answers the judge reads (ties -> judge's own answer first)
    pr, co = (c.pivot(index="item_id", columns="agent_id", values=v).reindex(idx) for v in ["pred", "correct"])
    for k, team in {"samefam": [J8, "qwen3-4b", J4], "cross2": [J8, "llama3.2-3b", J4], "cross4": [J8, *F4],
                    "judge4b": [J4, *F4]}.items():
        q = []
        for i in idx:
            v = [norm(pr.loc[i, a], ds[i]) for a in team]
            w = vote(v)
            q.append(0.0 if w is None else float(co.loc[i, team[v.index(w)]]))
        A[f"vote {k}"] = q
        ES[f"vote {k}"] = ES[k] - P[SYS[k][-1][:2]]
        LS[f"vote {k}"] = LS[k] - L[SYS[k][-1][:2]]
    assert A.notna().all().all(); print(len(A))
    ref, n = ES["SC-5 vote"], len(ES)
    out = []
    for k in ES:
        lo, hi = boot(lambda i: ES[k].to_numpy()[i].mean(), n)
        rl, rh = boot(lambda i: ES[k].to_numpy()[i].mean() / ref.to_numpy()[i].mean(), n)
        out.append(dict(setup=k, acc=100 * A[k].mean(), E=ES[k].mean(), E_lo=lo, E_hi=hi, vs_sc5=ES[k].mean() / ref.mean(),
                        r_lo=rl, r_hi=rh, latency_s=LS[k].mean(), **{z: 100 * A[k][ds == z].mean() for z in ds.unique()}))
    o = pd.DataFrame(out); table(o, "advising_accuracy_energy"); print(o.round(2).to_string(index=False))
    t = []
    for a, b in [(k, "SC-5 vote") for k in ["self", "samefam", "cross2", "cross4", "judge4b", "alone 8b"]] + [("judge4b", "alone 8b"), ("judge4b", "alone 4b")] + [(k, f"vote {k}") for k in ["samefam", "cross2", "cross4", "judge4b"]]:
        x = 100 * (A[a] - A[b]).to_numpy(); lo, hi = boot(lambda i: x[i].mean(), len(x))
        t.append(dict(a=a, b=b, diff=x.mean(), lo=lo, hi=hi))
    t = pd.DataFrame(t); table(t, "advising_vs_sc5"); print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
