"""Accuracy and energy of every mechanism (RQ4): offline replay on the test split, direct and CoT mode.

Energy accounting follows the table. Delegation picks argmax bid; ties are resolved by the exact
expectation over a uniform random tie-break (point estimates) and by one seeded random draw (paired tests).
Committees top-k rank agents by recalibrated bid (ties: higher calib accuracy). Cost-aware delegation and
cascades use per-agent calib-split mean energies as the predicted cost. CoT-mode implicit delegation uses the
recalibrated direct-mode confidence; GSM8K has no direct call, so those items fall back to verbal recal bids.

Outputs: mechanisms.csv, mechanism_tests.csv, best_committee_by_budget.csv,
data/processed/mech_items.parquet (per-item outcomes).

Usage: python -m src.analysis.mechanisms
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

from src.analysis import vote_rules as V
from src.analysis.common import (MCQ, SEED, agents, boot, holm, load_log, mean_offdiag, n_eff, pareto, phi_matrix,
                                 proc_dir, table, tie_expect)

MODES = {"direct": MCQ, "cot": ["mmlu_pro", "arc_challenge", "gsm8k"]}
LAMBDAS = np.linspace(0, 1, 21)
TAUS = np.linspace(0, 1, 21)
N_POOLS, POOL = 200, 6


def realize(score, rng):
    """One uniform random tie-break among argmax columns -> chosen column per row."""
    s = np.where(np.isnan(score), -np.inf, score)
    tied = s == s.max(1, keepdims=True)
    r = rng.random(s.shape) * tied
    return r.argmax(1)


def masked_vote(D, W, tb):
    """Weighted plurality where W (N,A) holds each agent's weight (0 = not in committee)."""
    oh = D["codes"][:, :, None] == np.arange(D["O"])[None, None, :]
    score = (oh * W[:, :, None]).sum(1)
    score = score + V.EPS * (oh * (np.nan_to_num(tb) * (W != 0))[:, :, None]).max(1)
    score = np.where((oh & (W != 0)[:, :, None]).any(1), score, -np.inf)
    win = score.argmax(1)
    win[~np.isfinite(score.max(1))] = -1
    return (win == D["gold"]).astype(float)


def context(log, rc, mode, ds, order):
    D = V.arrays(log, mode, "test", ds, order)
    if D is None:
        return None
    C = V.arrays(log, mode, "calib", ds, order)
    items = D["items"]

    def mat(df, col, split="test"):
        x = df[(df["mode"] == mode) & (df.split == split) & (df.dataset == ds)]
        return x.pivot(index="item_id", columns="agent_id", values=col).reindex(index=items if split == "test" else None,
                                                                                columns=order)

    D["Ea"], D["Eb"], D["Ed"] = (mat(log, c).to_numpy(float) for c in ["E_answer", "E_bid", "E_direct"])
    D["p_raw"], D["p_rec"], D["p_inc"], D["p_imp"] = (mat(rc, c).to_numpy(float) for c in
                                                       ["p_bid_raw", "p_bid_recal", "p_inc_raw", "p_imp_recal"])
    D["acc_c"] = C["correct"].mean(0) if C is not None else np.full(len(order), 0.5)
    D["Ehat"] = mat(log, "E_answer", "calib").mean(axis=0).to_numpy(float)
    m = float(np.median(D["n_options"])) if ds != "gsm8k" else np.nan
    D["w_np"] = V.np_weights(D["acc_c"], m) if ds != "gsm8k" else np.ones(len(order))
    D["tb"] = D["conf"] if np.isfinite(D["conf"]).any() else np.broadcast_to(D["acc_c"], D["correct"].shape)
    D["Y"] = D["correct"].astype(float)
    D["ds"] = ds
    return D


def evaluate(D, mode, cols, rng):
    """Per-item (ok, E, ok_draw) for every mechanism using only agent columns `cols`."""
    cols = list(cols)
    A = len(cols)
    Y, Ea, Eb, Ed = D["Y"][:, cols], D["Ea"][:, cols], D["Eb"][:, cols], D["Ed"][:, cols]
    N = len(Y)
    res = {}
    sub = dict(D, codes=D["codes"][:, cols], tb=np.asarray(D["tb"])[:, cols])
    allW = np.ones((N, A))
    sumEb = Eb.sum(1)
    for i, c in enumerate(cols):
        res[("single", D["agents"][c], "")] = (Y[:, i], Ea[:, i], Y[:, i])
    for rule, w in [("plurality", np.ones(A)), ("np", D["w_np"][cols])]:
        ok = masked_vote(sub, allW * w, sub["tb"])
        res[("full_vote", rule, A)] = (ok, Ea.sum(1), ok)

    def deleg(score, name, param, bid_cost):
        ok = tie_expect(score, Y)
        e = bid_cost + tie_expect(score, Ea)
        pick = realize(score, rng)
        res[(name, param, "")] = (ok, e, Y[np.arange(N), pick])

    deleg(D["p_raw"][:, cols], "delegate", "raw", sumEb)
    deleg(D["p_rec"][:, cols], "delegate", "recal", sumEb)
    deleg(D["p_inc"][:, cols], "delegate", "incentive_raw", sumEb)
    if mode == "cot":
        if D["ds"] == "gsm8k":
            deleg(D["p_rec"][:, cols], "delegate", "implicit_recal", sumEb)
        else:
            deleg(D["p_imp"][:, cols], "delegate", "implicit_recal", Ed.sum(1))

    # committees: top-k by recalibrated bid (ties -> higher calib accuracy)
    rank_score = np.nan_to_num(D["p_rec"][:, cols], nan=-1) + 1e-6 * D["acc_c"][cols][None, :]
    order_k = np.argsort(-rank_score, axis=1)
    for k in range(2, A):
        mask = np.zeros((N, A))
        np.put_along_axis(mask, order_k[:, :k], 1.0, axis=1)
        e = sumEb + (Ea * mask).sum(1)
        for rule, w in [("plurality", np.ones(A)), ("np", D["w_np"][cols])]:
            ok = masked_vote(sub, mask * w, sub["tb"])
            res[("committee", rule, k)] = (ok, e, ok)

    # cost-aware delegation
    Eh = D["Ehat"][cols]
    for lam in LAMBDAS:
        s = D["p_rec"][:, cols] - lam * Eh[None, :] / np.nanmax(Eh)
        ok = tie_expect(s, Y)
        pick = realize(s, rng)
        res[("cost_aware", "recal", round(float(lam), 3))] = (ok, sumEb + tie_expect(s, Ea), Y[np.arange(N), pick])

    # cascade: cheapest first; direct mode checks recal implicit conf after answering,
    # CoT mode checks the recal verbal bid before answering
    chain = np.argsort(Eh)
    conf = D["p_imp"][:, cols] if mode == "direct" else D["p_rec"][:, cols]
    for tau in TAUS:
        ok, e = np.zeros(N), np.zeros(N)
        open_ = np.ones(N, bool)
        for pos, j in enumerate(chain):
            last = pos == len(chain) - 1
            if mode == "direct":
                e[open_] += Ea[open_, j]
            else:
                e[open_] += Eb[open_, j]
            accept = open_ & ((np.nan_to_num(conf[:, j], nan=0) >= tau) | last)
            if mode != "direct":
                e[accept] += Ea[accept, j]
            ok[accept] = Y[accept, j]
            open_ &= ~accept
        res[("cascade", "recal", round(float(tau), 3))] = (ok, e, ok)

    # oracle: cheapest correct agent; if none correct, cheapest agent
    anyc = Y.max(1)
    Ec = np.where(Y > 0, Ea, np.inf).min(1)
    res[("oracle", "", "")] = (anyc, np.where(anyc > 0, Ec, Ea.min(1)), anyc)
    return res


def pool_results(ctxs, mode, cols, rng):
    """Concatenate per-dataset outcomes into one item set per mechanism."""
    out = {}
    for D in ctxs:
        for k, (ok, e, od) in evaluate(D, mode, cols, rng).items():
            o = out.setdefault(k, ([], [], []))
            o[0].append(ok), o[1].append(e), o[2].append(od)
    return {k: tuple(np.concatenate(x) for x in v) for k, v in out.items()}


def best_k(res, A, budget):
    """Best committee size within a budget: 1 = delegate(recal), 2..A-1 = committee plurality, A = full vote."""
    cand = [(1, res[("delegate", "recal", "")])] + [(k, res[("committee", "plurality", k)]) for k in range(2, A)] + \
           [(A, res[("full_vote", "plurality", A)])]
    feas = [(k, ok.mean()) for k, (ok, e, _) in cand if np.nanmean(e) <= budget]
    if not feas:
        return np.nan
    m = max(a for _, a in feas)
    return min(k for k, a in feas if a == m)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    log = load_log()
    rc = pd.read_parquet(proc_dir() / "recal.parquet")
    order = agents(log).agent_id.tolist()
    A = len(order)
    rng = np.random.default_rng(SEED)
    rows, tests, items_out, bk_rows = [], [], [], []
    for mode, dss in MODES.items():
        ctxs = [c for c in (context(log, rc, mode, ds, order) for ds in dss) if c is not None]
        if not ctxs:
            continue
        res = pool_results(ctxs, mode, range(A), rng)
        x = log[(log["mode"] == mode) & (log.split == "test")]
        R = x.E_answer.mean() / x.E_bid.mean()
        pts = []
        for (mech, param, k), (ok, e, od) in res.items():
            lo, hi = boot(lambda idx: ok[idx].mean(), len(ok))
            pts.append(dict(mode=mode, mechanism=mech, param=str(param), k=str(k), acc=ok.mean(), ci_lo=lo, ci_hi=hi,
                            energy_J=np.nanmean(e), energy_missing=int(np.isnan(e).sum()), n_items=len(ok), R=R))
            items_out.append(pd.DataFrame(dict(mode=mode, mechanism=mech, param=str(param), k=str(k), ok=ok, E=e, ok_draw=od)))
        pts = pd.DataFrame(pts)
        pts["pareto"] = pareto(pts[pts.mechanism != "oracle"]).reindex(pts.index).fillna(False)
        rows.append(pts)

        # H4a (CoT) / H4b (direct)
        fv_ok, fv_e, fv_od = res[("full_vote", "plurality", A)]
        E_fv = np.nanmean(fv_e)
        if mode == "cot":
            cands = {k: v for k, v in res.items() if k[0] == "delegate" or (k[0] == "committee" and int(k[2]) <= 3)}
            for lvl, frac in [("low", 1 / 3), ("medium", 2 / 3)]:
                feas = {k: v for k, v in cands.items() if np.nanmean(v[1]) <= frac * E_fv}
                if not feas:
                    continue
                kb = max(feas, key=lambda k: feas[k][0].mean())
                ok, e, od = feas[kb]
                d = ok - fv_ok
                lo, hi = boot(lambda idx: d[idx].mean(), len(d))
                tab = [[np.sum((od == 1) & (fv_od == 1)), np.sum((od == 1) & (fv_od == 0))],
                       [np.sum((od == 0) & (fv_od == 1)), np.sum((od == 0) & (fv_od == 0))]]
                disc = tab[0][1] + tab[1][0]
                p = mcnemar(tab, exact=disc < 25).pvalue if disc else 1.0
                tests.append(dict(hypothesis="H4a", mode=mode, stat=f"{lvl} budget (<= {frac:.2f} x full vote): best {kb} acc - full vote acc",
                                  value=d.mean(), ci_lo=lo, ci_hi=hi, p=p,
                                  note=f"energy {np.nanmean(e):.2f} J vs full vote {E_fv:.2f} J; supported if value >= 0 at both budgets"))
        dr_ok, dr_e, _ = res[("delegate", "recal", "")]
        ratio = lambda idx: np.nanmean(dr_e[idx]) / np.nanmean(fv_e[idx])  # noqa: E731
        lo, hi = boot(ratio, len(dr_e))
        tests.append(dict(hypothesis="H4b" if mode == "direct" else "H4b-contrast", mode=mode,
                          stat="E(delegate recal) / E(full vote)", value=ratio(np.arange(len(dr_e))), ci_lo=lo, ci_hi=hi,
                          p=np.nan, note=f"R={R:.2f}; H4b supported (direct) if ci_hi >= 1 (no energy advantage)"))

        # best k by budget (F5) for the full population
        Es = [np.nanmean(v[1]) for k, v in res.items() if k[0] in ("delegate", "committee", "full_vote")]
        for b in np.geomspace(min(Es), max(Es), 12):
            bk_rows.append(dict(mode=mode, pool="all", budget_J=b, best_k=best_k(res, A, b)))

        # H4c: random pools of 6
        if A > POOL:
            phi = phi_matrix(1 - np.concatenate([c["Y"] for c in ctxs]))
            prng = np.random.default_rng(SEED + 1)
            # budget = the pool's full-vote energy (primary: full vote always feasible); 50% as sensitivity
            bks, nes = {1.0: [], 0.5: []}, []
            for _ in range(N_POOLS):
                cols = np.sort(prng.choice(A, POOL, replace=False))
                r = pool_results(ctxs, mode, cols, prng)
                fv = np.nanmean(r[("full_vote", "plurality", POOL)][1])
                for f in bks:
                    bks[f].append(best_k(r, POOL, f * fv))
                nes.append(n_eff(POOL, mean_offdiag(phi, cols)))
            for f, b in bks.items():
                s = stats.spearmanr(nes, b, nan_policy="omit")
                tests.append(dict(hypothesis="H4c" if f == 1.0 else "H4c-sensitivity", mode=mode,
                                  stat=f"Spearman(best k at budget {f:.0%} of pool full vote, n_eff), {N_POOLS} pools of {POOL}",
                                  value=s.statistic, ci_lo=np.nan, ci_hi=np.nan, p=s.pvalue,
                                  note=f"supported if rho > 0; {int(np.sum(np.isfinite(b)))} pools with a feasible mechanism"))
            bk_rows += [dict(mode=mode, pool=f"pool{i}", budget_J=np.nan, best_k=b, best_k_50=b5, n_eff=n)
                        for i, (b, b5, n) in enumerate(zip(bks[1.0], bks[0.5], nes))]

    allp = pd.concat(rows, ignore_index=True)
    table(allp, "mechanisms")
    t = pd.DataFrame(tests)
    if len(t):
        m = t.p.notna()
        t.loc[m, "p_holm"] = holm(t.p[m])
    table(t, "mechanism_tests")
    table(pd.DataFrame(bk_rows), "best_committee_by_budget")
    pd.concat(items_out, ignore_index=True).to_parquet(proc_dir() / "mech_items.parquet", index=False)



if __name__ == "__main__":
    main()
