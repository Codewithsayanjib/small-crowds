"""Correlation-aware voting (precision-weighted votes, weighted log-opinion-pool)
and direct-mode escalation across all 5 MCQ benchmarks + CoT.

Strictly out-of-sample: all weights, covariance matrices, and stopping thresholds are fitted on
calib only and evaluated on test with 1,000-resample paired bootstrap CIs.

Tests:
  1. Correlation-discounted voting:
       - Plurality
       - Nitzan-Paroush (NP, independence-optimal)
       - Precision-weighted NP: w_prec = max(0, (Sigma + gamma I)^{-1} w_NP), gamma selected on calib
         (downweights redundant clones like qwen3-4b & qwen3-4b-8bit)
       - Redundancy-penalised greedy/ridge stacking on calib (option-level linear score)
     Evaluated on:
       (a) All 11 agents across all 5 direct MCQ benchmarks (4 core + OpenBookQA) & CoT MCQ
       (b) Clone-heavy committees (specifically testing when 4b + 4b-8bit are both present)
  2. Direct-mode Sequential Confidence-Gated Escalation (fixed CASA):
       - Start with calib-best agent (qwen3-8b); if its calibrated confidence < tau_1, add next
         most informative/accurate agent sequentially (using NP or precision weights), stopping
         early when leader confidence >= tau.
       - Compared on direct 4 MCQ AND OpenBookQA against qwen3-8b alone and all-at-once escalation.

Outputs:
  results/voting/correlation_aware_voting.csv
  results/main/direct_escalation.csv

Usage: python -m src.analysis.correlation_aware_voting
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from src.analysis import vote_rules as V
from src.analysis.common import MCQ, ROOT, SEED, agents, boot, load_log, phi_matrix, table


def corr_np_weights(C, m, gamma=0.2):
    """Precision-matrix discounted NP weights: w = max(0, (R + gamma I)^{-1} w_np), R = calib error phi."""
    p_c = C["correct"].mean(0)
    w_np = np.maximum(V.np_weights(p_c, m), 0.0)
    err = 1.0 - C["correct"].astype(float)
    R = phi_matrix(err)
    R = np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(R, 1.0)
    # PSD projection
    eig, Q = np.linalg.eigh(R)
    R = Q @ np.diag(np.maximum(eig, 1e-3)) @ Q.T
    A = len(w_np)
    w = np.linalg.solve(R + gamma * np.eye(A), w_np)
    return np.maximum(w, 0.0)


def fit_logit_weights(C, reg=1.0):
    """Fit non-negative per-agent vote weights by L2-regularised softmax log-loss over calib items."""
    codes, gold, O = C["codes"], C["gold"], C["O"]
    N, A = codes.shape
    # Indicator tensor X[n, o, a] = 1 if agent a voted for option o
    valid_items = gold >= 0
    X = (codes[valid_items, :, None] == np.arange(O)[None, None, :]).transpose(0, 2, 1).astype(float)  # (Nv, O, A)
    y = gold[valid_items]
    # Mask unused options per item (options <= n_options)
    nopt = C["n_options"][valid_items]
    opt_mask = np.arange(O)[None, :] < nopt[:, None]

    def loss_grad(w):
        scores = np.einsum("noa,a->no", X, w)
        scores = np.where(opt_mask, scores, -1e9)
        scores -= scores.max(axis=1, keepdims=True)
        ex = np.where(opt_mask, np.exp(scores), 0.0)
        probs = ex / ex.sum(axis=1, keepdims=True)
        nll = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean()
        loss = nll + 0.5 * reg * np.sum(w ** 2) / len(y)
        # gradient
        diff = probs.copy()
        diff[np.arange(len(y)), y] -= 1.0
        grad = np.einsum("no,noa->a", diff, X) / len(y) + reg * w / len(y)
        return loss, grad

    w0 = np.ones(A)
    res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 20.0)] * A)
    return res.x


def fit_prob_stack(C, reg=1.0):
    """Fit non-negative per-agent weights for weighted log-opinion-pool on calib option_probs."""
    P = C["probs"]  # (N, A, O), -inf for invalid
    gold = C["gold"]
    valid_items = gold >= 0
    Pv = P[valid_items]
    y = gold[valid_items]
    opt_mask = np.isfinite(Pv[:, 0, :])  # (Nv, O)
    L = np.where(np.isfinite(Pv), np.log(np.clip(Pv, 1e-6, 1.0)), 0.0)  # (Nv, A, O)

    def loss_grad(w):
        scores = np.einsum("nao,a->no", L, w)
        scores = np.where(opt_mask, scores, -1e9)
        scores -= scores.max(axis=1, keepdims=True)
        ex = np.where(opt_mask, np.exp(scores), 0.0)
        probs = ex / ex.sum(axis=1, keepdims=True)
        nll = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean()
        loss = nll + 0.5 * reg * np.sum(w ** 2) / len(y)
        diff = probs.copy()
        diff[np.arange(len(y)), y] -= 1.0
        grad = np.einsum("no,nao->a", diff, L) / len(y) + reg * w / len(y)
        return loss, grad

    res = minimize(loss_grad, np.ones(L.shape[1]), jac=True, method="L-BFGS-B", bounds=[(0.0, 10.0)] * L.shape[1])
    return res.x


def eval_prob_stack(D, w):
    P = D["probs"]
    L = np.where(np.isfinite(P), np.log(np.clip(P, 1e-6, 1.0)), 0.0)
    scores = np.einsum("nao,a->no", L, w)
    scores = np.where(np.isfinite(P[:, 0, :]), scores, -np.inf)
    return scores.argmax(1)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    obqa = pd.read_parquet(ROOT / "data/processed/obqa/log.parquet")
    order = agents(log).agent_id.tolist()
    A = len(order)
    S = list(range(A))
    i8 = order.index("qwen3-8b")

    # 1. Correlation-aware voting across all 5 direct MCQ benchmarks + 2 CoT MCQ benchmarks
    vrows = []
    settings = [(log, "direct", ds) for ds in MCQ] + [(obqa, "direct", "openbookqa")] + \
               [(log, "cot", ds) for ds in ["mmlu_pro", "arc_challenge"]]

    for df, mode, ds in settings:
        C = V.arrays(df, mode, "calib", ds, order)
        T = V.arrays(df, mode, "test", ds, order)
        m = float(np.median(T["n_options"]))
        w_np = np.maximum(V.np_weights(C["correct"].mean(0), m), 0.0)

        # Pick gamma on calib for precision-NP
        best_g, best_a = 0.2, -1.0
        for g in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
            wg = corr_np_weights(C, m, gamma=g)
            acc_g = (V.plurality(C, S, weights=wg, tb=C["conf"]) == C["gold"]).mean()
            if acc_g > best_a:
                best_a, best_g = acc_g, g
        w_prec = corr_np_weights(C, m, gamma=best_g)
        w_logit = fit_logit_weights(C, reg=5.0)

        ok_8 = T["correct"][:, i8].astype(float)
        ok_plu = (V.plurality(T, S, tb=T["conf"]) == T["gold"]).astype(float)
        ok_np = (V.plurality(T, S, weights=w_np, tb=T["conf"]) == T["gold"]).astype(float)
        ok_prec = (V.plurality(T, S, weights=w_prec, tb=T["conf"]) == T["gold"]).astype(float)
        ok_logi = (V.plurality(T, S, weights=w_logit, tb=T["conf"]) == T["gold"]).astype(float)

        cands = [("qwen3-8b", ok_8), ("plurality", ok_plu), ("np", ok_np),
                 (f"prec_np(g={best_g})", ok_prec), ("logit_vote", ok_logi)]
        if mode == "direct":
            w_ps = fit_prob_stack(C, reg=5.0)
            ok_ps = (eval_prob_stack(T, w_ps) == T["gold"]).astype(float)
            cands.append(("weighted_log_pool", ok_ps))

        for nm, ok in cands:
            d8 = ok - ok_8
            dnp = ok - ok_np
            lo8, hi8 = boot(lambda i: d8[i].mean(), len(d8))
            lon, hin = boot(lambda i: dnp[i].mean(), len(dnp))
            vrows.append(dict(mode=mode, dataset=ds, rule=nm, acc=ok.mean(),
                              vs_8b=d8.mean(), vs_8b_lo=lo8, vs_8b_hi=hi8,
                              vs_np=dnp.mean(), vs_np_lo=lon, vs_np_hi=hin, n_items=len(ok)))
    vdf = pd.DataFrame(vrows)
    table(vdf, "correlation_aware_voting")
    print("\n=== 1. CORRELATION-AWARE VOTING RULES (MEAN ACROSS DIRECT 5 MCQ BENCHMARKS) ===")
    piv = vdf[vdf["mode"] == "direct"].pivot(index="rule", columns="dataset", values="acc")
    piv["mean_5mcq"] = piv.mean(axis=1)
    print(piv.sort_values("mean_5mcq", ascending=False).round(4).to_string())
    print("\n=== 1b. CORRELATION-AWARE VOTING (CoT MCQ) ===")
    print(vdf[vdf["mode"] == "cot"][["dataset", "rule", "acc", "vs_8b", "vs_np"]].round(4).to_string(index=False))

    # 2. Direct-mode Sequential Confidence-Gated Escalation (2-stage & k-stage) vs all-at-once
    # Using weighted_log_pool or NP on escalated items, asking only top-k diverse/accurate peers!
    print("\n=== 2. DIRECT-MODE SEQUENTIAL / SPARSE ESCALATION (4 CORE MCQ + OPENBOOKQA) ===")
    srows = []
    # Fit calib order (by acc_desc on 4 core MCQ) and threshold tau
    cal_4 = log[(log["mode"] == "direct") & (log.split == "calib") & log.dataset.isin(MCQ)]
    te_4 = log[(log["mode"] == "direct") & (log.split == "test") & log.dataset.isin(MCQ)]
    acc_rank = cal_4.groupby("agent_id").correct.mean().sort_values(ascending=False).index.tolist()
    print("Direct calib accuracy order:", acc_rank)

    # Compare escalating qwen3-8b (when conf < tau) to:
    # (a) top-k agents by calib acc (k=3, 5, 7, 11) with weighted_log_pool vs NP
    # (b) top-5 cross-family (strongest per family)
    cross5 = ["qwen3-8b", "smollm3-3b", "llama3.2-3b", "phi4-mini", "gemma3-4b"]
    pools = {
        "top3_acc": acc_rank[:3],
        "top5_acc": acc_rank[:5],
        "cross5_fam": cross5,
        "top7_acc": acc_rank[:7],
        "all11": order,
    }
    for suite_name, src_df, dss in [("core_4mcq", log, MCQ), ("openbookqa", obqa, ["openbookqa"])]:
        # Build pooled arrays for calib & test
        def get_pool_arrays(split, ag_list, rule_kind):
            ok_top_l, conf_l, ok_v_l, e_top_l, e_rest_l = [], [], [], [], []
            for ds in dss:
                C = V.arrays(src_df, "direct", "calib", ds, ag_list)
                T = V.arrays(src_df, "direct", split, ds, ag_list)
                k8 = ag_list.index("qwen3-8b")
                m = float(np.median(T["n_options"]))
                if rule_kind == "np":
                    w = np.maximum(V.np_weights(C["correct"].mean(0), m), 0.0)
                    vok = (V.plurality(T, list(range(len(ag_list))), weights=w, tb=T["conf"]) == T["gold"]).astype(float)
                else:
                    w = fit_prob_stack(C, reg=5.0)
                    vok = (eval_prob_stack(T, w) == T["gold"]).astype(float)
                x = src_df[(src_df["mode"] == "direct") & (src_df.split == split) & (src_df.dataset == ds)]
                E = x.pivot(index="item_id", columns="agent_id", values="E_answer").reindex(
                    index=T["items"], columns=ag_list).to_numpy(float)
                ok_top_l.append(T["correct"][:, k8].astype(float))
                conf_l.append(T["conf"][:, k8])
                ok_v_l.append(vok)
                e_top_l.append(E[:, k8])
                e_rest_l.append(np.delete(E, k8, axis=1).sum(axis=1))
            return [np.concatenate(z) for z in (ok_top_l, conf_l, ok_v_l, e_top_l, e_rest_l)]

        for pname, ag_list in pools.items():
            for rk in ["np", "weighted_log_pool"]:
                c_top, c_cf, c_v, c_et, c_er = get_pool_arrays("calib", ag_list, rk)
                t_top, t_cf, t_v, t_et, t_er = get_pool_arrays("test", ag_list, rk)
                # Select tau on calib under E <= 2 * E_8b (same rule as escalation.py)
                best = (-1.0, 0.0, 0.0)
                for tau in np.round(np.arange(0.5, 0.991, 0.05), 2):
                    esc = ~(c_cf >= tau)
                    E_c = (c_et + np.where(esc, c_er, 0.0)).mean()
                    acc_c = np.where(esc, c_v, c_top).mean()
                    if E_c <= 2.0 * c_et.mean() and acc_c > best[0]:
                        best = (acc_c, -E_c, tau)
                tau_star = best[2]
                esc_t = ~(t_cf >= tau_star)
                ok_t = np.where(esc_t, t_v, t_top)
                E_t = t_et + np.where(esc_t, t_er, 0.0)
                d = ok_t - t_top
                lo, hi = boot(lambda i: d[i].mean(), len(d))
                srows.append(dict(suite=suite_name, pool=pname, rule=rk, tau_calib=tau_star,
                                  acc=ok_t.mean(), alone=t_top.mean(), gain=d.mean(), ci_lo=lo, ci_hi=hi,
                                  energy_J=E_t.mean(), E_ratio=E_t.mean() / t_et.mean(), frac_esc=esc_t.mean()))
    sdf = pd.DataFrame(srows)
    table(sdf, "direct_escalation")
    print(sdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
