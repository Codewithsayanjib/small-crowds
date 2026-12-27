"""Extra analysis, not in the paper: centralised LinUCB router vs decentralised bid-based delegation under task-mix shift
. Direct mode, MCQ test items.

Features: dataset one-hot + standardised prompt length + qwen3-0.6b implicit confidence + bias.
Running the router means running qwen3-0.6b once, so E_router = that agent's direct-mode energy per item.
Reward = correct - LAMBDA * E / E_max (E includes E_router for the router, the bid round for delegation).
Scenarios: iid (20 random orders), shift (items sorted into dataset blocks, 20 orders), join (qwen3-8b
unavailable for the first half, 20 random orders). Optional MiniLM features are not used.

Outputs: router.csv.

Usage: python -m src.analysis.router [--lam 0.5] [--alpha 1.0]
"""
import argparse

import numpy as np
import pandas as pd

from src.analysis.common import MCQ, SEED, agents, load_log, proc_dir, table, tie_expect

FEATURE_AGENT = "qwen3-0.6b"
LATE_AGENT = "qwen3-8b"


def linucb(X, R, avail, alpha):
    """X (T,d), R (T,A) rewards, avail (T,A) bool -> chosen arm per step."""
    T, d = X.shape
    A = R.shape[1]
    Ainv = np.stack([np.eye(d)] * A)
    b = np.zeros((A, d))
    pick = np.empty(T, int)
    for t in range(T):
        x = X[t]
        theta = np.einsum("aij,aj->ai", Ainv, b)
        ucb = theta @ x + alpha * np.sqrt(np.einsum("i,aij,j->a", x, Ainv, x))
        ucb[~avail[t]] = -np.inf
        a = int(np.argmax(ucb))
        pick[t] = a
        Ai = Ainv[a]
        Ax = Ai @ x
        Ainv[a] = Ai - np.outer(Ax, Ax) / (1 + x @ Ax)
        b[a] += R[t, a] * x
    return pick


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--orders", type=int, default=20)
    a = ap.parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    if FEATURE_AGENT not in order:
        print(f"{FEATURE_AGENT} missing; skipping router")
        return
    d = log[(log["mode"] == "direct") & log.dataset.isin(MCQ)]
    rc = pd.read_parquet(proc_dir() / "recal.parquet")
    rc = rc[rc["mode"] == "direct"]
    piv = lambda x, c: x.pivot(index="item_id", columns="agent_id", values=c)[order]  # noqa: E731
    cal, te = d[d.split == "calib"], d[d.split == "test"]
    Emax = cal.groupby("agent_id").E_answer.mean().max()
    Y, E, Eb = piv(te, "correct").astype(float), piv(te, "E_answer"), piv(te, "E_bid")
    items = Y.index
    meta = te.groupby("item_id")[["dataset"]].first().reindex(items)
    f = te[te.agent_id == FEATURE_AGENT].set_index("item_id").reindex(items)
    pl = f.prompt_tokens.astype(float)
    pl_c = cal[cal.agent_id == FEATURE_AGENT].prompt_tokens.astype(float)
    X = np.column_stack([np.ones(len(items))] + [(meta.dataset == ds).to_numpy(float) for ds in MCQ] +
                        [((pl - pl_c.mean()) / pl_c.std()).to_numpy(), f.implicit_conf.to_numpy(float)])
    E_router = f.E_answer.to_numpy(float)
    Yn, En = Y.to_numpy(), E.to_numpy(float)
    R = Yn - a.lam * (En + E_router[:, None]) / Emax
    # decentralised: delegation by recalibrated bids (all agents bid every item)
    s = rc[rc.split == "test"].pivot(index="item_id", columns="agent_id", values="p_bid_recal").reindex(index=items, columns=order).to_numpy()
    Ebs = Eb.to_numpy(float).sum(1)
    # best fixed agent: highest mean reward on calib
    Yc, Ec = piv(cal, "correct").astype(float), piv(cal, "E_answer")
    best = order[int(np.argmax((Yc - a.lam * Ec / Emax).mean().to_numpy()))]
    bi = order.index(best)
    late = order.index(LATE_AGENT) if LATE_AGENT in order else None

    rows = []
    for sc in ["iid", "shift", "join"]:
        for o in range(a.orders):
            rng = np.random.default_rng(SEED + o)
            if sc == "shift":
                blocks = rng.permutation(MCQ)
                perm = np.concatenate([rng.permutation(np.where(meta.dataset.to_numpy() == ds)[0]) for ds in blocks])
            else:
                perm = rng.permutation(len(items))
            avail = np.ones((len(perm), len(order)), bool)
            if sc == "join" and late is not None:
                avail[: len(perm) // 2, late] = False
            pick = linucb(X[perm], R[perm], avail, a.alpha)
            t = np.arange(len(perm))
            s_av = np.where(avail, s[perm], np.nan)
            del_ok = tie_expect(s_av, Yn[perm])
            del_E = np.where(avail, Eb.to_numpy(float)[perm], 0).sum(1) + tie_expect(s_av, En[perm])
            fixed = bi if not (sc == "join" and bi == late) else None
            hind = np.where(avail, R[perm], -np.inf)
            for pol, ok, e in [
                ("router_linucb", Yn[perm][t, pick], En[perm][t, pick] + E_router[perm]),
                ("delegate_recal", del_ok, del_E),
            ] + ([("best_fixed_calib", Yn[perm][:, fixed], En[perm][:, fixed])] if fixed is not None else []):
                rew = ok - a.lam * e / Emax
                rows.append(dict(scenario=sc, order=o, policy=pol, acc=ok.mean(), energy_J=e.mean(), reward=rew.mean(),
                                 regret_vs_best_arm_per_item=hind.max(1).mean() - rew.mean() if pol == "router_linucb" else np.nan,
                                 reward_second_half=rew[len(rew) // 2:].mean()))
    res = pd.DataFrame(rows)
    summ = res.groupby(["scenario", "policy"]).agg(acc=("acc", "mean"), energy_J=("energy_J", "mean"), reward=("reward", "mean"),
                                                   reward_sd=("reward", "std"), reward_2nd_half=("reward_second_half", "mean"),
                                                   oracle_regret=("regret_vs_best_arm_per_item", "mean")).reset_index()
    summ["lambda"], summ["best_fixed_agent"] = a.lam, best
    table(summ, "router")



if __name__ == "__main__":
    main()
