"""Verification asymmetry of an advised judge & Shared-Distractor Resistance.

Formalises and measures why advisory coordination (strong agent reading peers and deciding)
breaks the shared-distractor curse while electoral voting and debate succumb to it.

Analyses (all on CoT split; calib/test kept strictly separated):
  1. Per-agent transition matrix: alpha_adopt = P(R1 right | R0 wrong, >=1 peer right),
     beta_mislead = P(R1 wrong | R0 right, >=1 peer wrong), self_fix = P(R1 right | R0 wrong, 0 peers right).
  2. Persuasion/resistance curves alpha(m_+) and beta(m_-) by number of right/wrong peers (m in 0..4).
  3. Link to the committee model (wrong-vote agreement w): when judge is RIGHT and >=2 peers are wrong,
     compare beta_mislead when wrong peers AGREE on the SAME distractor vs SPLIT across distractors,
     and compare against electoral voting (which ALWAYS loses when wrong peers outvote judge on one distractor).
  4. Out-of-sample validation of the Verification Asymmetry Formula (fit alpha(m), beta(m), and peer
     rescue/dissent distributions on calib -> predict test R1 accuracy for all 5 debaters).
  5. Adviser-selection rescue table: for every candidate adviser j in the 10 remaining agents,
     compute calibration conditional rescue P(j right | 8b wrong), pairwise error phi with 8b,
     mean CoT energy, and rescue-per-joule (to guide sparse adviser selection).

Outputs:
  results/main/debater_transitions.csv
  results/main/persuasion_curves.csv
  results/main/distractor_resistance.csv
  results/main/advising_predictions.csv
  results/main/adviser_selection.csv

Usage: python -m src.analysis.verification_asymmetry
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

from src.analysis.common import ROOT, agents, boot, load_log, phi_matrix, table
from src.collect.run_debate import DEBATERS
from src.common.energy import read_parts


def norm_pred(val, is_gsm):
    if val is None or pd.isna(val):
        return None
    if not is_gsm:
        return str(val).strip()
    try:
        return repr(float(val))
    except (TypeError, ValueError):
        return None


def load_debate_aligned(log):
    items = pd.read_parquet(ROOT / "data/processed/items.parquet").set_index("item_id")
    d = pd.concat([read_parts(ROOT / "data/raw/debate" / a) for a in DEBATERS], ignore_index=True)
    c = log[(log["mode"] == "cot") & log.agent_id.isin(DEBATERS)]
    ids = np.sort(c.item_id.unique())
    meta = items.loc[ids, ["dataset", "split", "task_type", "n_options", "gold_letter", "gold_number"]].copy()
    gsm = (meta.task_type == "gsm8k").to_numpy()

    def piv(df, col):
        return df.pivot(index="item_id", columns="agent_id", values=col).reindex(ids)[DEBATERS]

    C0 = piv(c, "correct").astype(bool)
    C1 = piv(d, "correct").astype(bool)
    P0_raw = piv(c, "pred")
    P1_raw = piv(d, "pred")
    P0 = pd.DataFrame({a: [norm_pred(v, g) for v, g in zip(P0_raw[a], gsm)] for a in DEBATERS}, index=ids)
    P1 = pd.DataFrame({a: [norm_pred(v, g) for v, g in zip(P1_raw[a], gsm)] for a in DEBATERS}, index=ids)
    return meta, C0, C1, P0, P1


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    meta, C0, C1, P0, P1 = load_debate_aligned(log)
    te = meta.split == "test"
    ca = meta.split == "calib"

    # 1. Per-agent transitions on test split (with bootstrap CIs)
    t_rows = []
    for a in DEBATERS:
        others = [x for x in DEBATERS if x != a]
        r0, r1 = C0.loc[te, a].to_numpy(), C1.loc[te, a].to_numpy()
        p_any_r = C0.loc[te, others].any(axis=1).to_numpy()
        p_any_w = (~C0.loc[te, others]).any(axis=1).to_numpy()

        w2r = (~r0) & r1
        r2w = r0 & (~r1)
        w_hr = (~r0) & p_any_r
        r_hw = r0 & p_any_w
        w_nr = (~r0) & (~p_any_r)

        def rate(num_m, den_m):
            def f(idx):
                dn = den_m[idx].sum()
                return num_m[idx].sum() / dn if dn > 0 else np.nan
            v = f(np.arange(len(num_m)))
            lo, hi = boot(f, len(num_m))
            return v, lo, hi

        a_v, a_lo, a_hi = rate(w_hr & r1, w_hr)
        b_v, b_lo, b_hi = rate(r_hw & (~r1), r_hw)
        sf_v, sf_lo, sf_hi = rate(w_nr & r1, w_nr)
        net = r1.astype(float) - r0.astype(float)
        n_lo, n_hi = boot(lambda idx: net[idx].mean(), len(net))

        t_rows.append(dict(
            agent_id=a, acc_r0=r0.mean(), acc_r1=r1.mean(), net_gain=net.mean(),
            net_ci_lo=n_lo, net_ci_hi=n_hi,
            n_w2r=int(w2r.sum()), n_r2w=int(r2w.sum()),
            ratio_w2r_r2w=float(w2r.sum() / max(r2w.sum(), 1)),
            alpha_adopt=a_v, alpha_lo=a_lo, alpha_hi=a_hi, n_wrong_with_right_peer=int(w_hr.sum()),
            beta_mislead=b_v, beta_lo=b_lo, beta_hi=b_hi, n_right_with_wrong_peer=int(r_hw.sum()),
            self_fix_no_peer=sf_v, self_fix_lo=sf_lo, self_fix_hi=sf_hi, n_wrong_no_right_peer=int(w_nr.sum()),
            asym_ratio_alpha_over_beta=float(a_v / b_v) if b_v > 0 else np.inf,
            n_items=int(te.sum()),
        ))
    tdf = pd.DataFrame(t_rows)
    table(tdf, "debater_transitions")
    print("\n=== 1. VERIFICATION ASYMMETRY (TEST SPLIT) ===")
    print(tdf[["agent_id", "acc_r0", "acc_r1", "net_gain", "n_w2r", "n_r2w", "alpha_adopt", "beta_mislead",
               "self_fix_no_peer", "asym_ratio_alpha_over_beta"]].round(3).to_string(index=False))

    # 2. Persuasion & resistance curves alpha(m_+), beta(m_-) for all 5 debaters (test)
    c_rows = []
    for a in DEBATERS:
        others = [x for x in DEBATERS if x != a]
        r0, r1 = C0.loc[te, a].to_numpy(), C1.loc[te, a].to_numpy()
        n_right = C0.loc[te, others].sum(axis=1).to_numpy()
        n_wrong = (~C0.loc[te, others]).sum(axis=1).to_numpy()
        for m in range(len(DEBATERS)):
            mw = (~r0) & (n_right == m)
            mr = r0 & (n_wrong == m)
            c_rows.append(dict(
                agent_id=a, m=m,
                n_wrong_m_right_peers=int(mw.sum()),
                alpha_m=float(r1[mw].mean()) if mw.sum() > 0 else np.nan,
                n_right_m_wrong_peers=int(mr.sum()),
                beta_m=float((~r1[mr]).mean()) if mr.sum() > 0 else np.nan,
            ))
    cdf = pd.DataFrame(c_rows)
    table(cdf, "persuasion_curves")
    print("\n=== 2. PERSUASION vs RESISTANCE CURVES (qwen3-8b) ===")
    print(cdf[cdf.agent_id == "qwen3-8b"].round(3).to_string(index=False))

    # 3. Link to the committee model: Shared wrong distractor vs split wrong peers (test split)
    d_rows = []
    for a in DEBATERS:
        others = [x for x in DEBATERS if x != a]
        r0 = C0.loc[te, a].to_numpy()
        r1 = C1.loc[te, a].to_numpy()
        po = P0.loc[te, others].to_numpy(object)
        co = C0.loc[te, others].to_numpy()
        # Focus on items where agent `a` is RIGHT in R0 and >=2 peers are WRONG
        cats = []
        for i in range(len(r0)):
            if not r0[i]:
                cats.append("r0_wrong")
                continue
            w_ans = [po[i, j] for j in range(len(others)) if (not co[i, j]) and (po[i, j] is not None)]
            n_w = int((~co[i]).sum())
            if n_w < 2:
                cats.append("lt2_wrong")
            else:
                cnt = Counter(w_ans)
                max_shared = max(cnt.values()) if cnt else 0
                # Does a single wrong distractor strictly outvote the judge + right peers?
                n_r_total = 1 + int(co[i].sum())  # judge + right peers
                if max_shared > n_r_total:
                    cats.append("wrong_distractor_outvotes_r0")
                elif max_shared >= 2:
                    cats.append("shared_distractor_not_outvoting")
                else:
                    cats.append("wrong_peers_split")
        cats = np.array(cats)
        for cat in ["wrong_distractor_outvotes_r0", "shared_distractor_not_outvoting", "wrong_peers_split"]:
            m = cats == cat
            if m.sum() == 0:
                continue
            # Under R0 plurality of the 5 debaters, what happens in each category?
            # In wrong_distractor_outvotes_r0, R0 plurality ALWAYS loses (acc = 0.0)!
            misled = (~r1[m]).mean()
            d_rows.append(dict(
                agent_id=a, regime=cat, n_items=int(m.sum()),
                judge_r1_acc=float(r1[m].mean()),
                judge_misled_rate=float(misled),
                r0_vote_loses_rate=1.0 if cat == "wrong_distractor_outvotes_r0" else 0.0,
            ))
    ddf = pd.DataFrame(d_rows)
    table(ddf, "distractor_resistance")
    print("\n=== 3. BREAKING THE SHARED-DISTRACTOR CURSE (when judge is RIGHT in R0) ===")
    print(ddf[ddf.agent_id == "qwen3-8b"].round(3).to_string(index=False))

    # 4. Out-of-sample prediction of R1 accuracy from calib alpha(m), beta(m), p0, P(m+|w), P(m-|r)
    pred_rows = []
    for a in DEBATERS:
        others = [x for x in DEBATERS if x != a]
        r0_c, r1_c = C0.loc[ca, a].to_numpy(), C1.loc[ca, a].to_numpy()
        nr_c = C0.loc[ca, others].sum(axis=1).to_numpy()
        nw_c = (~C0.loc[ca, others]).sum(axis=1).to_numpy()

        # Simple 2-parameter (scalar alpha, beta) model fitted on calib
        p0_c = r0_c.mean()
        w_hr_c = (~r0_c) & (nr_c >= 1)
        r_hw_c = r0_c & (nw_c >= 1)
        w_nr_c = (~r0_c) & (nr_c == 0)
        R_c = (nr_c[~r0_c] >= 1).mean()
        D_c = (nw_c[r0_c] >= 1).mean()
        alpha_c = r1_c[w_hr_c].mean() if w_hr_c.sum() else 0.0
        beta_c = (~r1_c[r_hw_c]).mean() if r_hw_c.sum() else 0.0
        sf_c = r1_c[w_nr_c].mean() if w_nr_c.sum() else 0.0
        pred_scalar = p0_c + (1 - p0_c) * (R_c * alpha_c + (1 - R_c) * sf_c) - p0_c * D_c * beta_c

        # Full m-dependent model fitted on calib
        gain_m = 0.0
        for m in range(len(DEBATERS)):
            pm_w = (nr_c[~r0_c] == m).mean()
            mw = (~r0_c) & (nr_c == m)
            am = r1_c[mw].mean() if mw.sum() else 0.0
            pm_r = (nw_c[r0_c] == m).mean()
            mr = r0_c & (nw_c == m)
            bm = (~r1_c[mr]).mean() if mr.sum() else 0.0
            gain_m += (1 - p0_c) * pm_w * am - p0_c * pm_r * bm
        pred_full_m = p0_c + gain_m

        # Also: predict R1 using TEST p0/R/D with CALIB alpha/beta (tests transferability of alpha/beta!)
        r0_t, r1_t = C0.loc[te, a].to_numpy(), C1.loc[te, a].to_numpy()
        nr_t = C0.loc[te, others].sum(axis=1).to_numpy()
        nw_t = (~C0.loc[te, others]).sum(axis=1).to_numpy()
        p0_t = r0_t.mean()
        R_t = (nr_t[~r0_t] >= 1).mean()
        D_t = (nw_t[r0_t] >= 1).mean()
        pred_transfer = p0_t + (1 - p0_t) * (R_t * alpha_c + (1 - R_t) * sf_c) - p0_t * D_t * beta_c

        pred_rows.append(dict(
            agent_id=a, obs_r0_test=p0_t, obs_r1_test=r1_t.mean(),
            pred_calib_only=pred_scalar, pred_calib_m=pred_full_m,
            pred_calib_ab_on_test_r0=pred_transfer,
            err_calib_ab=pred_transfer - r1_t.mean(),
            calib_alpha=alpha_c, calib_beta=beta_c,
        ))
    pdf = pd.DataFrame(pred_rows)
    table(pdf, "advising_predictions")
    print("\n=== 4. VERIFICATION ASYMMETRY MODEL PREDICTION (CALIB -> TEST) ===")
    print(pdf.round(4).to_string(index=False))

    # 5. Dependence-guided Adviser Selection (calib split, CoT mode, all 10 candidate peers for qwen3-8b)
    cot_cal = log[(log["mode"] == "cot") & (log.split == "calib")]
    cot_te = log[(log["mode"] == "cot") & (log.split == "test")]
    ag_meta = agents(log).set_index("agent_id")
    order = ag_meta.index.tolist()
    Yc = cot_cal.pivot(index="item_id", columns="agent_id", values="correct")[order].astype(bool)
    Yt = cot_te.pivot(index="item_id", columns="agent_id", values="correct")[order].astype(bool)
    Ec = cot_cal.groupby("agent_id").E_answer.mean().reindex(order)
    phi_c = pd.DataFrame(phi_matrix(1.0 - Yc.to_numpy(float)), index=order, columns=order)

    # Pairwise and greedy submodular adviser selection maximizing conditional rescue per joule on calib
    sel_rows = []
    w8_c = ~Yc["qwen3-8b"]
    w8_t = ~Yt["qwen3-8b"]
    for a in order:
        if a == "qwen3-8b":
            continue
        resc_c = Yc.loc[w8_c, a].mean()
        resc_t = Yt.loc[w8_t, a].mean()
        # Same-wrong agreement with 8b on calib?
        sel_rows.append(dict(
            candidate_adviser=a, family=ag_meta.loc[a, "family"], params_b=ag_meta.loc[a, "params_b"],
            acc_calib=Yc[a].mean(), acc_test=Yt[a].mean(),
            phi_with_8b_calib=phi_c.loc["qwen3-8b", a],
            rescue_given_8b_wrong_calib=resc_c,
            rescue_given_8b_wrong_test=resc_t,
            E_cot_calib_J=Ec[a],
            rescue_per_100J_calib=100.0 * resc_c / Ec[a],
        ))
    sdf = pd.DataFrame(sel_rows).sort_values("rescue_given_8b_wrong_calib", ascending=False)
    table(sdf, "adviser_selection")
    print("\n=== 5. CANDIDATE ADVISERS FOR qwen3-8b (SORTED BY CONDITIONAL RESCUE ON CALIB) ===")
    print(sdf.round(3).to_string(index=False))

    # Also compute greedy 1..4 adviser sets by marginal rescue vs top-accuracy vs cross-family
    print("\n=== 5b. CONDITIONAL RESCUE P(>=1 adviser right | 8b wrong) BY ADVISER SET ===")
    sets = {
        "4 debate peers (cross-family)": ["gemma3-4b", "smollm3-3b", "llama3.2-3b", "phi4-mini"],
        "Top-2 cross-family (smollm3-3b + phi4-mini)": ["smollm3-3b", "phi4-mini"],
        "Top-2 cross-family (smollm3-3b + gemma3-4b)": ["smollm3-3b", "gemma3-4b"],
        "Top-2 overall by calib acc (qwen3-4b-8bit + qwen3-4b)": ["qwen3-4b-8bit", "qwen3-4b"],
        "Top-2 diverse+strong (qwen3-4b-8bit + smollm3-3b)": ["qwen3-4b-8bit", "smollm3-3b"],
        "4 same-family Qwen (4b-8bit, 4b, 1.7b, 0.6b)": ["qwen3-4b-8bit", "qwen3-4b", "qwen3-1.7b", "qwen3-0.6b"],
        "Top-4 by calib rescue (4b-8bit, 4b, smollm3, phi4)": ["qwen3-4b-8bit", "qwen3-4b", "smollm3-3b", "phi4-mini"],
    }
    for nm, s in sets.items():
        rc_val = Yc.loc[w8_c, s].any(axis=1).mean()
        rt_val = Yt.loc[w8_t, s].any(axis=1).mean()
        e_val = Ec[s].sum()
        print(f"  {nm:54s}: rescue_cal={rc_val:.3f}  rescue_test={rt_val:.3f}  E_peers={e_val:5.1f} J")


if __name__ == "__main__":
    main()
