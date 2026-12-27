"""Extra analysis, not in the paper: warm-Started Contextual Router vs Fixed Agents & Escalation.

Diagnoses whether RQ5 LinUCB's poor performance (59.2% vs best_fixed 69.3%) was caused by
cold-starting on test + over-exploration (alpha=1.0) + double-charging E_router, or whether
centralised routing with weak 0.6b features still trails single-agent/escalation even when fixed.

Outputs: results/extra/router_warmstart.csv
Usage: python -m src.analysis.router_warmstart
"""
import argparse

import numpy as np
import pandas as pd

from src.analysis.common import MCQ, SEED, agents, load_log, table


def linucb_warm(Xc, Rc, Xt, Rt, avail_t, alpha, warm=True):
    d, A = Xc.shape[1], Rc.shape[1]
    Ainv = np.stack([np.eye(d)] * A)
    b = np.zeros((A, d))
    if warm:
        # Full-information warm start on calib split (since every agent was run on calib)
        for a in range(A):
            M = np.eye(d) + Xc.T @ Xc
            Ainv[a] = np.linalg.inv(M)
            b[a] = Xc.T @ Rc[:, a]
    T = len(Xt)
    pick = np.empty(T, int)
    for t in range(T):
        x = Xt[t]
        theta = np.einsum("aij,aj->ai", Ainv, b)
        ucb = theta @ x + alpha * np.sqrt(np.einsum("i,aij,j->a", x, Ainv, x))
        ucb[~avail_t[t]] = -np.inf
        a = int(np.argmax(ucb))
        pick[t] = a
        Ai = Ainv[a]
        Ax = Ai @ x
        Ainv[a] = Ai - np.outer(Ax, Ax) / (1 + x @ Ax)
        b[a] += Rt[t, a] * x
    return pick


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    d = log[(log["mode"] == "direct") & log.dataset.isin(MCQ)]
    piv = lambda x, c: x.pivot(index="item_id", columns="agent_id", values=c)[order]  # noqa: E731
    cal, te = d[d.split == "calib"], d[d.split == "test"]
    Emax = cal.groupby("agent_id").E_answer.mean().max()
    fi = order.index("qwen3-0.6b")

    def prep(df, pl_mu, pl_sd):
        Y = piv(df, "correct").astype(float)
        E = piv(df, "E_answer").astype(float)
        items = Y.index
        meta = df.groupby("item_id")[["dataset"]].first().reindex(items)
        f = df[df.agent_id == "qwen3-0.6b"].set_index("item_id").reindex(items)
        pl = (f.prompt_tokens.astype(float) - pl_mu) / pl_sd
        X = np.column_stack([np.ones(len(items))] + [(meta.dataset == ds).to_numpy(float) for ds in MCQ] +
                            [pl.to_numpy(), f.implicit_conf.to_numpy(float)])
        E_r = f.E_answer.to_numpy(float)
        # Do not double-charge qwen3-0.6b when router picks qwen3-0.6b itself
        E_tot = E.to_numpy() + E_r[:, None]
        E_tot[:, fi] = E_r
        return X, Y.to_numpy(), E.to_numpy(), E_tot

    f_cal = cal[cal.agent_id == "qwen3-0.6b"].prompt_tokens.astype(float)
    Xc, Yc, Ec, Etc = prep(cal, f_cal.mean(), f_cal.std())
    Xt, Yt, Et, Ett = prep(te, f_cal.mean(), f_cal.std())

    rows = []
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(Xt))
    avail = np.ones((len(Xt), len(order)), bool)
    for lam in [0.1, 0.25, 0.5]:
        Rc = Yc - lam * Etc / Emax
        Rt = Yt - lam * Ett / Emax
        # Best fixed on calib
        R_fix_c = Yc - lam * Ec / Emax
        bf = int(np.argmax(R_fix_c.mean(0)))
        ok_bf, e_bf = Yt[:, bf], Et[:, bf]
        rows.append(dict(lam=lam, policy=f"best_fixed({order[bf]})", warm=True, alpha=np.nan,
                         acc=ok_bf.mean(), energy_J=e_bf.mean(), reward=(ok_bf - lam * e_bf / Emax).mean()))
        for warm, alpha in [(False, 1.0), (True, 0.2), (True, 0.05), (True, 0.0)]:
            p = linucb_warm(Xc, Rc, Xt[perm], Rt[perm], avail, alpha=alpha, warm=warm)
            t = np.arange(len(perm))
            ok = Yt[perm][t, p]
            e = Ett[perm][t, p]
            rows.append(dict(lam=lam, policy="linucb", warm=warm, alpha=alpha,
                             acc=ok.mean(), energy_J=e.mean(), reward=(ok - lam * e / Emax).mean()))
    df = pd.DataFrame(rows)
    table(df, "router_warmstart")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
