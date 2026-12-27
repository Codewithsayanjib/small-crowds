"""Self-consistency, and OpenBookQA replication of the committee model.

SC  : measured energy for data/raw/sc (same attribution as the main log); SC-n = plurality of the greedy chain
      plus the first n-1 sampled chains (ties -> earliest chain, i.e. greedy). Compared on the CoT test split
      with qwen3-8b alone, the 11-agent plurality vote and escalation (calib-selected threshold),
      paired bootstrap over items.
OBQA: needs data/processed/obqa/log.parquet (python -m src.analysis.build_log --raw data/raw/obqa
      --items data/processed/items_obqa.parquet --out data/processed/obqa/log.parquet).
      All committee parameters from the OBQA calib split; accuracy on the OBQA test split. Models compared:
      independent (Condorcet), beta-binomial majority, correlated plurality (exchangeable),
      correlated plurality with heterogeneous accuracies (Gaussian copula). Also voting vs best member and bids.

Outputs: self_consistency.csv, self_consistency_tests.csv, openbookqa_agents.csv, openbookqa_voting.csv, openbookqa_committees.csv,
         openbookqa_model.csv
Usage: python -m src.analysis.self_consistency [--skip-sc] [--skip-obqa]
"""
import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import vote_rules as V
from src.analysis.casa import baselines, build
from src.analysis.common import ROOT, boot, load_log, mean_offdiag, phi_matrix, table, table_path
from src.analysis.committee_model import bb_majority, plurality_urn
from src.analysis.member_accuracy_model import near_psd, predict as hetero_predict, tetrachoric
from src.common.energy import idle_power_w, load_power, read_parts, window_energy


def sc_energy(p):
    raw = ROOT / "data/raw/sc"
    pi = idle_power_w(raw, p)
    b = read_parts(raw / "blocks")
    res = [window_energy(p, r.t_start, r.t_end, pi) for r in b.itertuples()]
    b["energy_J"], b["energy_ok"] = [r[0] for r in res], [r[2] for r in res]
    rows = pd.concat([read_parts(raw / a) for a in ["qwen3-8b", "qwen3-4b"]], ignore_index=True)
    bb = b.set_index("block_id")
    share = rows.latency_s / rows.groupby("block_id").latency_s.transform("sum")
    rows["E"] = np.where(rows.block_id.map(bb.energy_ok).fillna(False).astype(bool),
                         rows.block_id.map(bb.energy_J) * share, np.nan)
    print(f"SC: {len(b)} blocks, energy_ok {b.energy_ok.mean():.1%}, idle {pi:.2f} W")
    return rows


def vote(preds):
    v = [x for x in preds if x is not None and not (isinstance(x, float) and np.isnan(x)) and not pd.isna(x)]
    if not v:
        return None
    c = Counter(v)
    m = max(c.values())
    return next(x for x in v if c[x] == m)


def run_sc(log):
    p = load_power()
    rows = sc_energy(p)
    items = pd.read_parquet(ROOT / "data/processed/items.parquet").set_index("item_id")
    allA = sorted(log.agent_id.unique())
    t_esc = float(pd.read_csv(table_path("escalation_selected")).set_index("mode").t_selected_on_calib["cot"])
    parts = build(log, "cot", "test", allA)
    order = np.concatenate([P["T"]["items"] for P in parts])
    ok8, E8, okX, EX = baselines(log, "cot", "test", allA, t_esc)
    okV = np.concatenate([(V.plurality(P["T"], list(range(len(allA))), tb=P["T"]["conf"]) == P["T"]["gold"])
                          for P in parts]).astype(float)
    EV = np.concatenate([P["E"].sum(1) for P in parts])
    res = {"qwen3-8b alone": (ok8, E8), "11-agent plurality": (okV, EV), "escalation (X2)": (okX, EX)}
    c = log[(log["mode"] == "cot") & (log.split == "test")]

    def num(x):
        try:
            return None if x is None or pd.isna(x) else repr(float(x))
        except (TypeError, ValueError):
            return None

    for a in ["qwen3-8b", "qwen3-4b"]:
        g = c[c.agent_id == a].set_index("item_id").reindex(order)
        s = rows[rows.agent_id == a]
        sp = s.pivot(index="item_id", columns="sample", values="pred").reindex(order)
        se = s.pivot(index="item_id", columns="sample", values="E").reindex(order)
        gsm = items.loc[order, "task_type"].to_numpy() == "gsm8k"
        g0 = [num(x) if m else x for x, m in zip(g.pred.astype(object), gsm)]
        for n in [1, 3, 5]:
            ok, E = [], g.E_answer.to_numpy(float).copy()
            for j in range(1, n):
                E += se[j].to_numpy(float)
            for i, iid in enumerate(order):
                preds = [g0[i]] + [sp.loc[iid, j] for j in range(1, n)]
                w = vote(preds)
                it = items.loc[iid]
                if w is None:
                    ok.append(0.0)
                elif it.task_type == "gsm8k":
                    ok.append(float(abs(float(w) - it.gold_number) < 1e-6))
                else:
                    ok.append(float(w == it.gold_letter))
            res[f"SC-{n} {a}"] = (np.array(ok), E)
    out, tests = [], []
    for k, (ok, E) in res.items():
        out.append(dict(method=k, acc=ok.mean(), energy_J=np.nanmean(E), n_items=len(ok)))
    for k in ["SC-3 qwen3-8b", "SC-5 qwen3-8b", "SC-5 qwen3-4b"]:
        for ref in ["qwen3-8b alone", "11-agent plurality", "escalation (X2)"]:
            d = res[k][0] - res[ref][0]
            lo, hi = boot(lambda i: d[i].mean(), len(d))
            tests.append(dict(method=k, reference=ref, diff=d.mean(), ci_lo=lo, ci_hi=hi,
                              energy_ratio=np.nanmean(res[k][1]) / np.nanmean(res[ref][1])))
    o, t = pd.DataFrame(out), pd.DataFrame(tests)
    table(o, "self_consistency")
    table(t, "self_consistency_tests")
    print(o.round(4).to_string(index=False))
    print(t.round(4).to_string(index=False))


def run_obqa():
    log = pd.read_parquet(ROOT / "data/processed/obqa/log.parquet")
    order = sorted(log.agent_id.unique())
    ds = "openbookqa"
    T, C = V.arrays(log, "direct", "test", ds, order), V.arrays(log, "direct", "calib", ds, order)
    A, K = len(order), 3.0
    acc_c, acc_t = C["correct"].mean(0), T["correct"].mean(0)
    x = log[log.split == "calib"]
    bid = x.groupby("agent_id").bid_neutral.mean().reindex(order).to_numpy()
    E = log[log.split == "test"].groupby("agent_id").E_answer.mean().reindex(order).to_numpy()
    ag = pd.DataFrame(dict(agent_id=order, acc_calib=acc_c, acc_test=acc_t, mean_bid_calib=bid,
                           overconfidence=bid / 100 - acc_c, E_answer_J=E))
    rho_s, p_s = stats.spearmanr(acc_c, ag.overconfidence)
    tt = log[log.split == "test"]
    routed = tt.loc[tt.groupby("item_id").bid_neutral.idxmax()].agent_id.value_counts(normalize=True)
    ag["share_routed_by_raw_bid"] = ag.agent_id.map(routed).fillna(0.0)
    table(ag, "openbookqa_agents")
    print(ag.round(3).to_string(index=False))
    print(f"spearman(acc, overconfidence) = {rho_s:.2f} (p={p_s:.3f})")

    best = int(np.argmax(acc_c))
    ok_best = T["correct"][:, best].astype(float)
    vrows = []
    w_np = V.np_weights(acc_c, 4.0)
    for name, win in [("plurality", V.plurality(T, list(range(A)), tb=T["conf"])),
                      ("np", V.plurality(T, list(range(A)), weights=w_np, tb=T["conf"]))]:
        ok = (win == T["gold"]).astype(float)
        d = ok - ok_best
        lo, hi = boot(lambda i: d[i].mean(), len(d))
        vrows.append(dict(rule=name, k=A, acc=ok.mean(), best_single=order[best], best_acc=ok_best.mean(),
                          gain=d.mean(), ci_lo=lo, ci_hi=hi, n=len(ok)))

    phi = phi_matrix(1.0 - C["correct"].astype(float))
    cc, g = C["codes"], C["gold"]
    wrong = (cc >= 0) & (cc != g[:, None])
    same = np.zeros((A, A))
    both = np.zeros((A, A))
    for i in range(A):
        for j in range(A):
            if i != j:
                m = wrong[:, i] & wrong[:, j]
                both[i, j], same[i, j] = m.sum(), (m & (cc[:, i] == cc[:, j])).sum()
    ok_c = C["correct"].astype(bool)
    Tm = np.eye(A)
    for i in range(A):
        for j in range(i + 1, A):
            Tm[i, j] = Tm[j, i] = tetrachoric(ok_c[:, i], ok_c[:, j])
    com = []
    for k in (3, 5, 7):
        for S in itertools.combinations(range(A), k):
            S = list(S)
            sub = np.ix_(S, S)
            rho = mean_offdiag(phi, S)
            w = same[sub].sum() / both[sub].sum() if both[sub].sum() > 0 else 1 / K
            pbar = acc_c[S].mean()
            Ts = Tm[sub]
            okc = (V.plurality(T, S, tb=T["conf"]) == T["gold"]).mean()
            com.append(dict(k=k, members="|".join(order[i] for i in S), acc=okc, best_member_acc=acc_t[S].max(),
                            mean_acc_calib=pbar, rho_calib=rho, wrong_agree_calib=w,
                            pred_independent=V.poisson_binomial_majority(acc_c[S]),
                            pred_betabinom=bb_majority(k, pbar, rho),
                            pred_plurality_corr=plurality_urn(k, pbar, rho, w, K),
                            pred_hetero_full=hetero_predict(acc_c[S], near_psd(Ts), w, K)))
    com = pd.DataFrame(com)
    for k in (3, 5, 7):
        gk = com[com.k == k]
        vrows.append(dict(rule=f"plurality, all k={k} committees", k=k, acc=gk.acc.mean(),
                          share_beating_best_member=(gk.acc > gk.best_member_acc).mean(), n=len(gk)))
    table(pd.DataFrame(vrows), "openbookqa_voting")
    table(com, "openbookqa_committees")
    th = []
    for name, col in [("independent (Condorcet)", "pred_independent"), ("beta-binomial majority", "pred_betabinom"),
                      ("correlated plurality, exchangeable", "pred_plurality_corr"),
                      ("correlated plurality, heterogeneous", "pred_hetero_full")]:
        e = com[col] - com.acc
        th.append(dict(model=name, mae=e.abs().mean(), bias=e.mean(), r=np.corrcoef(com[col], com.acc)[0, 1],
                       n=len(com)))
    th = pd.DataFrame(th)
    table(th, "openbookqa_model")
    print(pd.DataFrame(vrows).round(4).to_string(index=False))
    print(th.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-sc", action="store_true")
    ap.add_argument("--skip-obqa", action="store_true")
    a = ap.parse_args()
    if not a.skip_sc:
        run_sc(load_log())
    if not a.skip_obqa:
        run_obqa()


if __name__ == "__main__":
    main()
