"""Voting rules (RQ2). Direct mode on MCQ (7 rules); CoT mode: plurality (+NP on MCQ).

Every committee with k in {3,5,7} plus the full population, per dataset, test split.
NP weights and the independence prediction use calib-split accuracies; phi for n_eff uses the test split
of that dataset (as regresses observed gains on observed n_eff).

Outputs: voting_rules.csv (full population, rule x dataset, bootstrap CI), voting_by_size.csv,
voting_tests.csv, data/processed/committees.parquet.

Usage: python -m src.analysis.voting [--crosscheck]
"""
import argparse
import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.analysis import vote_rules as V
from src.analysis.common import MCQ, agents, boot, load_log, mean_offdiag, n_eff, phi_matrix, proc_dir, table

KS = (3, 5, 7)
RULES_DIRECT = ["plurality", "borda", "copeland", "approval", "np", "linear_pool", "log_pool"]


def winners(D, S, rule, w_np, tb):
    if rule == "plurality":
        return V.plurality(D, S, tb=tb)
    if rule == "np":
        return V.plurality(D, S, weights=w_np, tb=tb)
    return {"borda": V.borda, "copeland": V.copeland, "approval": V.approval,
            "linear_pool": V.linear_pool, "log_pool": V.log_pool}[rule](D, S)


def setting(log, mode, ds, order):
    """Arrays for test, plus calib accuracies, NP weights, tie-break scores and test phi."""
    T = V.arrays(log, mode, "test", ds, order)
    C = V.arrays(log, mode, "calib", ds, order)
    if T is None or C is None:
        return None
    acc_c = C["correct"].mean(0)
    m = float(np.median(T["n_options"])) if ds != "gsm8k" else np.nan
    w_np = V.np_weights(acc_c, m) if ds != "gsm8k" else None
    tb = T["conf"] if np.isfinite(T["conf"]).any() else np.broadcast_to(acc_c, T["correct"].shape)
    phi = phi_matrix(1.0 - T["correct"].astype(float))
    return dict(T=T, acc_c=acc_c, w_np=w_np, tb=tb, phi=phi, acc_t=T["correct"].mean(0))


def crosscheck(D, order, n=200, seed=0):
    """Compare plurality/Borda/Copeland winners with pref_voting on items with a unique winner."""
    try:
        from pref_voting.profiles import Profile
        from pref_voting.scoring_methods import borda as pv_borda, plurality as pv_plur
        from pref_voting.c1_methods import copeland as pv_cope
    except Exception as e:  # noqa: BLE001
        return f"pref_voting unavailable: {e}"
    rng = np.random.default_rng(seed)
    S = list(range(len(order)))
    ours = {"plurality": V.plurality(D, S), "borda": V.borda(D, S), "copeland": V.copeland(D, S)}
    agree, tot = {k: 0 for k in ours}, {k: 0 for k in ours}
    for i in rng.choice(len(D["items"]), size=min(n, len(D["items"])), replace=False):
        no = int(D["n_options"][i])
        rankings = [list(np.argsort(-D["probs"][i, a, :no])) for a in S]
        prof = Profile(rankings)
        for name, f in [("plurality", pv_plur), ("borda", pv_borda), ("copeland", pv_cope)]:
            w = f(prof)
            if len(w) == 1:
                tot[name] += 1
                agree[name] += int(w[0] == ours[name][i])
    return "; ".join(f"{k}: {agree[k]}/{tot[k]} unique-winner items agree" for k in ours)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crosscheck", action="store_true", help="check 3 rules against pref_voting")
    a = ap.parse_args()
    log = load_log()
    order = agents(log).agent_id.tolist()
    A = len(order)
    rows, full = [], []
    for mode, dss in [("direct", MCQ), ("cot", ["mmlu_pro", "arc_challenge", "gsm8k"])]:
        for ds in dss:
            st = setting(log, mode, ds, order)
            if st is None:
                continue
            T = st["T"]
            rules = RULES_DIRECT if mode == "direct" else (["plurality"] if ds == "gsm8k" else ["plurality", "np"])
            if a.crosscheck and mode == "direct":
                print(f"[crosscheck {ds}]", crosscheck(T, order))
            # full population with bootstrap CIs
            S = list(range(A))
            best = int(np.argmax(st["acc_t"]))
            ok_best = T["correct"][:, best]
            for r in rules:
                ok = (winners(T, S, r, st["w_np"], st["tb"]) == T["gold"])
                lo, hi = boot(lambda idx: ok[idx].mean(), len(ok))
                dlo, dhi = boot(lambda idx: ok[idx].mean() - ok_best[idx].mean(), len(ok))
                full.append(dict(mode=mode, dataset=ds, rule=r, k=A, acc=ok.mean(), ci_lo=lo, ci_hi=hi,
                                 best_single=order[best], best_single_acc=ok_best.mean(),
                                 gain_vs_best=ok.mean() - ok_best.mean(), gain_ci_lo=dlo, gain_ci_hi=dhi,
                                 n_items=len(ok)))
            # all committees
            for k in sorted({*(k for k in KS if k < A), A}):  # the full population is the k = A committee
                for S in itertools.combinations(range(A), k):
                    S = list(S)
                    rho_t = mean_offdiag(st["phi"], S)
                    base = dict(mode=mode, dataset=ds, k=k, members="|".join(order[i] for i in S),
                                best_member_acc=st["acc_t"][S].max(), mean_member_acc=st["acc_t"][S].mean(),
                                std_acc_calib=st["acc_c"][S].std(), mean_acc_calib=st["acc_c"][S].mean(),
                                rho_test=rho_t, n_eff=n_eff(k, rho_t),
                                pred_independent=V.poisson_binomial_majority(st["acc_c"][S]))
                    for r in rules:
                        rows.append({**base, "rule": r, "acc": V.acc(T, winners(T, S, r, st["w_np"], st["tb"]))})
    com = pd.DataFrame(rows)
    com.to_parquet(proc_dir() / "committees.parquet", index=False)
    table(pd.DataFrame(full), "voting_rules")
    if com.empty:
        print("no committees (fewer agents than the smallest k)")
        return
    byk = com.groupby(["mode", "dataset", "rule", "k"]).agg(
        acc_mean=("acc", "mean"), acc_min=("acc", "min"), acc_max=("acc", "max"),
        best_member_mean=("best_member_acc", "mean"), n_committees=("acc", "size")).reset_index()
    plu = com[com.rule == "plurality"]
    gap = plu.assign(condorcet_gap=plu.pred_independent - plu.acc).groupby(["mode", "dataset", "k"]).condorcet_gap.agg(
        ["mean", "std"]).reset_index().rename(columns={"mean": "condorcet_gap_mean", "std": "condorcet_gap_sd"})
    table(byk.merge(gap, on=["mode", "dataset", "k"], how="left"), "voting_by_size")

    tests = []
    for mode, g in plu.groupby("mode"):
        y = (g.acc - g.best_member_acc).to_numpy()
        r2 = {}
        for x in ["n_eff", "k"]:
            X = g[x].to_numpy(float)
            r2[x] = sm.OLS(y, sm.add_constant(X)).fit().rsquared if X.std() > 0 else np.nan
        # bootstrap over committees for the R2 difference (committees overlap: indicative only)
        rng = np.random.default_rng(1)
        diffs = []
        for _ in range(1000):
            i = rng.integers(0, len(g), len(g))
            yy = y[i]
            vals = []
            for x in ["n_eff", "k"]:
                X = g[x].to_numpy(float)[i]
                vals.append(np.corrcoef(X, yy)[0, 1] ** 2 if X.std() > 0 else np.nan)
            diffs.append(vals[0] - vals[1])
        diffs = np.array(diffs)
        tests.append(dict(hypothesis="H2a", mode=mode, stat="R2(n_eff) - R2(k)", value=r2["n_eff"] - r2["k"],
                          ci_lo=np.nanpercentile(diffs, 2.5), ci_hi=np.nanpercentile(diffs, 97.5), p=np.nan,
                          note=f"R2 n_eff={r2['n_eff']:.3f}, R2 k={r2['k']:.3f}; y=plurality - best member; "
                               f"{len(g)} committee x dataset rows; supported if > 0"))
    npd = com[com.rule == "np"].merge(plu[["mode", "dataset", "members", "acc"]], on=["mode", "dataset", "members"],
                                      suffixes=("", "_plu"))
    for mode, g in npd.groupby("mode"):
        X = g.std_acc_calib.to_numpy(float)
        if X.std() == 0:
            continue
        r = sm.OLS((g.acc - g.acc_plu).to_numpy(), sm.add_constant(X)).fit()
        tests.append(dict(hypothesis="H2b", mode=mode, stat="slope of (NP - plurality) on std(member acc)",
                          value=r.params[1], ci_lo=r.conf_int()[1, 0], ci_hi=r.conf_int()[1, 1], p=r.pvalues[1],
                          note=f"R2={r.rsquared:.3f}; mean NP-plurality={np.mean(g.acc - g.acc_plu):.4f}; supported if slope > 0"))
    table(pd.DataFrame(tests), "voting_tests")


if __name__ == "__main__":
    main()
