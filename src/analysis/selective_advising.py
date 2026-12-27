"""Extra analysis, not in the paper: selective peer advising on full-corpus energy (Disagreement-Gated & Confidence-Gated) and Regime-Aware Coordination.

Strictly out-of-sample protocol: EVERY free choice (sentinel agent, confidence threshold tau,
per-regime policy under budget B) is selected ONLY on the calibration split (294 CoT items),
and evaluated on the disjoint test split (1,206 CoT items) with paired 1,000-resample bootstrap CIs
against all baselines (qwen3-8b alone, escalation, SC-3, SC-5, 11-agent NP vote, 5-agent Debate,
and Full Advising).

Honest energy accounting:
  - Direct-confidence gate honestly charges qwen3-8b's measured E_direct on every MCQ item where tau > 0.
  - Disagreement gate with a debate peer reuses that peer's round-0 CoT (no double counting!), paying only
    the remaining 3 peers + qwen3-8b round-1 revision when they disagree.
  - Disagreement gate with an SC chain charges qwen3-8b's measured SC sample-1 energy, and on disagreement
    pays all 4 debate peers + qwen3-8b round-1 revision.

Outputs:
  results/extra/selective_advising_sweep.csv
  results/extra/selective_advising_test.csv
  results/extra/selective_advising_paired.csv

Usage: python -m src.analysis.selective_advising
"""
import argparse

import numpy as np
import pandas as pd

from src.analysis import vote_rules as V
from src.analysis.common import ROOT, agents, boot, load_log, table
from src.analysis.verification_asymmetry import load_debate_aligned, norm_pred
from src.analysis.self_consistency import sc_energy, vote
from src.collect.run_debate import DEBATERS
from src.common.energy import idle_power_w, load_power, read_parts, window_energy

PEERS = [a for a in DEBATERS if a != "qwen3-8b"]
TAUS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 1.01]


def load_all_cot_arrays(log):
    meta, C0, C1, P0, P1 = load_debate_aligned(log)
    ids = meta.index.to_numpy()
    gsm = (meta.task_type == "gsm8k").to_numpy()
    p_pow = load_power()

    # Debate round-1 energy
    raw_d = ROOT / "data/raw/debate"
    pi_d = idle_power_w(raw_d, p_pow)
    bd = read_parts(raw_d / "blocks")
    res_d = [window_energy(p_pow, r.t_start, r.t_end, pi_d) for r in bd.itertuples()]
    bd["energy_J"], bd["energy_ok"] = [r[0] for r in res_d], [r[2] for r in res_d]
    bb = bd.set_index("block_id")
    d = pd.concat([read_parts(raw_d / a) for a in DEBATERS], ignore_index=True)
    d["E"] = d.block_id.map(bb.energy_J) * (d.latency_s / d.groupby("block_id").latency_s.transform("sum"))
    E1 = d.pivot(index="item_id", columns="agent_id", values="E").reindex(ids)[DEBATERS]

    # Round-0 CoT energy & direct confidence/energy
    c = log[log["mode"] == "cot"]
    E0 = c[c.agent_id.isin(DEBATERS)].pivot(index="item_id", columns="agent_id", values="E_answer").reindex(ids)[DEBATERS]
    E0_all = c.pivot(index="item_id", columns="agent_id", values="E_answer").reindex(ids)
    c8 = c[c.agent_id == "qwen3-8b"].set_index("item_id").reindex(ids)
    conf8 = c8.implicit_conf.to_numpy(float)
    E8_dir = c8.E_direct.fillna(0.0).to_numpy(float)

    # SC chains & energies for qwen3-8b
    sc = sc_energy(p_pow)
    sc8 = sc[sc.agent_id == "qwen3-8b"]
    sc_p_raw = sc8.pivot(index="item_id", columns="sample", values="pred").reindex(ids)
    sc_p = pd.DataFrame({j: [norm_pred(v, g) for v, g in zip(sc_p_raw[j], gsm)] for j in [1, 2, 3, 4]}, index=ids)
    sc_e = sc8.pivot(index="item_id", columns="sample", values="E").reindex(ids)[[1, 2, 3, 4]]

    # Baselines aligned to ids (calib + test)
    items = pd.read_parquet(ROOT / "data/processed/items.parquet").set_index("item_id").loc[ids]
    order_all = agents(log).agent_id.tolist()

    # 11-agent NP vote (calib-fitted weights, GSM8K uses plurality, same as paper_checks.py)
    np_ok = np.zeros(len(ids), float)
    for sp in ["calib", "test"]:
        for ds in ["mmlu_pro", "arc_challenge", "gsm8k"]:
            D_sp = V.arrays(log, "cot", sp, ds, order_all)
            D_cal = V.arrays(log, "cot", "calib", ds, order_all)
            p_c = D_cal["correct"].mean(0)
            w = V.np_weights(p_c, float(np.median(D_sp["n_options"]))) if ds != "gsm8k" else None
            tb = D_sp["conf"] if np.isfinite(D_sp["conf"]).any() else np.broadcast_to(p_c, D_sp["correct"].shape)
            ok = (V.plurality(D_sp, list(range(len(order_all))), weights=w, tb=tb) == D_sp["gold"]).astype(float)
            pos = pd.Series(np.arange(len(ids)), index=ids).loc[D_sp["items"]].to_numpy()
            np_ok[pos] = ok

    def score_votes(mat_obj):
        out = np.zeros(len(ids), float)
        for i in range(len(ids)):
            w = vote(mat_obj[i])
            it = items.iloc[i]
            if w is None:
                out[i] = 0.0
            elif gsm[i]:
                out[i] = float(abs(float(w) - it.gold_number) < 1e-6)
            else:
                out[i] = float(w == it.gold_letter)
        return out

    sc3_ok = score_votes(np.column_stack([P0["qwen3-8b"].to_numpy(object), sc_p[1].to_numpy(object), sc_p[2].to_numpy(object)]))
    sc5_ok = score_votes(np.column_stack([P0["qwen3-8b"].to_numpy(object)] + [sc_p[j].to_numpy(object) for j in [1, 2, 3, 4]]))
    sc3_E = E0["qwen3-8b"].to_numpy(float) + sc_e[1].to_numpy(float) + sc_e[2].to_numpy(float)
    sc5_E = sc3_E + sc_e[3].to_numpy(float) + sc_e[4].to_numpy(float)
    deb_ok = score_votes(P1.to_numpy(object))
    deb_E = E0.sum(axis=1).to_numpy(float) + E1.sum(axis=1).to_numpy(float)
    np_E = E0_all.sum(axis=1).to_numpy(float)
    esc_ok = np.where(gsm, np_ok, C0["qwen3-8b"].to_numpy(float))
    esc_E = np.where(gsm, np_E, E0["qwen3-8b"].to_numpy(float))

    return dict(
        meta=meta, ids=ids, gsm=gsm, C0=C0, C1=C1, P0=P0, P1=P1,
        E0=E0, E1=E1, E0_all=E0_all, conf8=conf8, E8_dir=E8_dir,
        sc_p=sc_p, sc_e=sc_e,
        baselines={
            "qwen3-8b alone": (C0["qwen3-8b"].to_numpy(float), E0["qwen3-8b"].to_numpy(float)),
            "Escalation (X2)": (esc_ok, esc_E),
            "SC-3 (qwen3-8b)": (sc3_ok, sc3_E),
            "SC-5 (qwen3-8b)": (sc5_ok, sc5_E),
            "11-agent NP vote": (np_ok, np_E),
            "Debate (5 agents, 1R)": (deb_ok, deb_E),
            "Full Advising (4 peers)": (C1["qwen3-8b"].to_numpy(float),
                                        E0.sum(axis=1).to_numpy(float) + E1["qwen3-8b"].to_numpy(float)),
        },
        np_ok=np_ok, np_E=np_E,
    )


def eval_disagreement_peer(D, sentinel, mask):
    """Run qwen3-8b + sentinel peer. If they disagree, summon remaining 3 peers + qwen3-8b revision."""
    p8 = D["P0"]["qwen3-8b"].to_numpy(object)[mask]
    ps = D["P0"][sentinel].to_numpy(object)[mask]
    disagree = (p8 != ps) | pd.isna(p8) | pd.isna(ps)
    ok = np.where(disagree, D["C1"]["qwen3-8b"].to_numpy(float)[mask], D["C0"]["qwen3-8b"].to_numpy(float)[mask])
    rem = [a for a in PEERS if a != sentinel]
    e_base = D["E0"]["qwen3-8b"].to_numpy(float)[mask] + D["E0"][sentinel].to_numpy(float)[mask]
    e_rem = D["E0"][rem].sum(axis=1).to_numpy(float)[mask] + D["E1"]["qwen3-8b"].to_numpy(float)[mask]
    E = e_base + np.where(disagree, e_rem, 0.0)
    return ok, E, disagree.mean()


def eval_disagreement_sc(D, mask, k_sc=1):
    """Run qwen3-8b greedy + k_sc sampled chains. If not all identical, summon 4 peers + qwen3-8b revision."""
    p8 = D["P0"]["qwen3-8b"].to_numpy(object)[mask]
    disagree = np.zeros(mask.sum(), dtype=bool)
    e_sc = np.zeros(mask.sum(), dtype=float)
    for j in range(1, k_sc + 1):
        pj = D["sc_p"][j].to_numpy(object)[mask]
        disagree |= (p8 != pj) | pd.isna(p8) | pd.isna(pj)
        e_sc += D["sc_e"][j].to_numpy(float)[mask]
    ok = np.where(disagree, D["C1"]["qwen3-8b"].to_numpy(float)[mask], D["C0"]["qwen3-8b"].to_numpy(float)[mask])
    e_adv = D["E0"][PEERS].sum(axis=1).to_numpy(float)[mask] + D["E1"]["qwen3-8b"].to_numpy(float)[mask]
    E = D["E0"]["qwen3-8b"].to_numpy(float)[mask] + e_sc + np.where(disagree, e_adv, 0.0)
    return ok, E, disagree.mean()


def eval_conf_plus_gsm(D, mask, tau, gsm_mode="sc1_disagree", sentinel="smollm3-3b"):
    """Confidence-gated advising on MCQ (honestly charging E_direct if tau > 0) + specified policy on GSM8K."""
    gsm = D["gsm"][mask]
    conf = D["conf8"][mask]
    r0 = D["C0"]["qwen3-8b"].to_numpy(float)[mask]
    r1 = D["C1"]["qwen3-8b"].to_numpy(float)[mask]
    e8 = D["E0"]["qwen3-8b"].to_numpy(float)[mask]
    ed = D["E8_dir"][mask]
    e_peers = D["E0"][PEERS].sum(axis=1).to_numpy(float)[mask]
    e1_8 = D["E1"]["qwen3-8b"].to_numpy(float)[mask]

    # MCQ part
    adv_mcq = (~gsm) & (~(conf >= tau))
    ok = np.where(adv_mcq, r1, r0).copy()
    e_gate = np.where((~gsm) & (tau > 0) & (tau < 1.005), ed, 0.0)
    E = e8 + e_gate + np.where(adv_mcq, e_peers + e1_8, 0.0)
    adv_flag = adv_mcq.copy()

    # GSM8K part
    if gsm_mode == "always_advise":
        ok[gsm] = r1[gsm]
        E[gsm] = e8[gsm] + e_peers[gsm] + e1_8[gsm]
        adv_flag[gsm] = True
    elif gsm_mode == "sc1_disagree":
        p8 = D["P0"]["qwen3-8b"].to_numpy(object)[mask]
        p1 = D["sc_p"][1].to_numpy(object)[mask]
        dis = (p8 != p1) | pd.isna(p8) | pd.isna(p1)
        g_dis = gsm & dis
        ok[gsm] = np.where(dis[gsm], r1[gsm], r0[gsm])
        E[gsm] = e8[gsm] + D["sc_e"][1].to_numpy(float)[mask][gsm] + np.where(dis[gsm], e_peers[gsm] + e1_8[gsm], 0.0)
        adv_flag[gsm] = dis[gsm]
    elif gsm_mode == "peer_disagree":
        p8 = D["P0"]["qwen3-8b"].to_numpy(object)[mask]
        ps = D["P0"][sentinel].to_numpy(object)[mask]
        dis = (p8 != ps) | pd.isna(p8) | pd.isna(ps)
        rem = [a for a in PEERS if a != sentinel]
        e_rem = D["E0"][rem].sum(axis=1).to_numpy(float)[mask]
        ok[gsm] = np.where(dis[gsm], r1[gsm], r0[gsm])
        E[gsm] = e8[gsm] + D["E0"][sentinel].to_numpy(float)[mask][gsm] + np.where(dis[gsm], e_rem[gsm] + e1_8[gsm], 0.0)
        adv_flag[gsm] = dis[gsm]
    elif gsm_mode == "sc1_vote11":
        # Regime-aware: on low-w GSM8K, if SC-2 disagrees, call 11-agent plurality vote!
        p8 = D["P0"]["qwen3-8b"].to_numpy(object)[mask]
        p1 = D["sc_p"][1].to_numpy(object)[mask]
        dis = (p8 != p1) | pd.isna(p8) | pd.isna(p1)
        ok[gsm] = np.where(dis[gsm], D["np_ok"][mask][gsm], r0[gsm])
        e_rest = D["np_E"][mask] - e8
        E[gsm] = e8[gsm] + D["sc_e"][1].to_numpy(float)[mask][gsm] + np.where(dis[gsm], e_rest[gsm], 0.0)
        adv_flag[gsm] = dis[gsm]
    elif gsm_mode == "always_vote11":
        ok[gsm] = D["np_ok"][mask][gsm]
        E[gsm] = D["np_E"][mask][gsm]
        adv_flag[gsm] = True
    return ok, E, adv_flag.mean()


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    D = load_all_cot_arrays(log)
    ca = (D["meta"].split == "calib").to_numpy()
    te = (D["meta"].split == "test").to_numpy()

    sweep = []
    # 1. Pure Disagreement-Gated Peer Advising (uniform across MCQ + GSM8K, zero direct pass!)
    for s in PEERS:
        ok_c, E_c, f_c = eval_disagreement_peer(D, s, ca)
        ok_t, E_t, f_t = eval_disagreement_peer(D, s, te)
        sweep.append(dict(family="DG-PA (peer)", config=s, acc_calib=ok_c.mean(), E_calib=E_c.mean(),
                          frac_adv_calib=f_c, acc_test=ok_t.mean(), E_test=E_t.mean(), frac_adv_test=f_t))
    for k_sc in [1, 2]:
        ok_c, E_c, f_c = eval_disagreement_sc(D, ca, k_sc=k_sc)
        ok_t, E_t, f_t = eval_disagreement_sc(D, te, k_sc=k_sc)
        sweep.append(dict(family="DG-PA (SC)", config=f"sc_k={k_sc}", acc_calib=ok_c.mean(), E_calib=E_c.mean(),
                          frac_adv_calib=f_c, acc_test=ok_t.mean(), E_test=E_t.mean(), frac_adv_test=f_t))

    # 2. Confidence-gated + GSM8K variants
    for gm in ["always_advise", "sc1_disagree", "peer_disagree", "sc1_vote11", "always_vote11"]:
        for tau in TAUS:
            ok_c, E_c, f_c = eval_conf_plus_gsm(D, ca, tau, gsm_mode=gm)
            ok_t, E_t, f_t = eval_conf_plus_gsm(D, te, tau, gsm_mode=gm)
            sweep.append(dict(family=f"CG-PA ({gm})", config=f"tau={tau:.2f}", acc_calib=ok_c.mean(), E_calib=E_c.mean(),
                              frac_adv_calib=f_c, acc_test=ok_t.mean(), E_test=E_t.mean(), frac_adv_test=f_t))
    sdf = pd.DataFrame(sweep)
    table(sdf, "selective_advising_sweep")

    print("\n=== DISAGREEMENT-GATED PEER ADVISING (UNIFORM ACROSS MCQ + GSM8K, NO DIRECT PASS) ===")
    print(sdf[sdf.family.str.startswith("DG-PA")].round(4).to_string(index=False))

    # Strict CALIB-ONLY selection of flagship policies under clean budgets:
    # (a) Best DG-PA (uniform, no direct pass) selected on calib
    # (b) Best CG-PA / RAC under B <= 100 J (matches Escalation/SC-3 ~95 J)
    # (c) Best CG-PA / RAC under B <= 140 J (strictly below SC-5 151 J)
    # (d) Best CG-PA / RAC under B <= 170 J (strictly below Full Advising 192 J & 11-vote 209 J)
    selected = {}

    # (a) Best DG-PA (peer sentinel) on calib
    sub_dg_peer = sdf[sdf.family == "DG-PA (peer)"]
    best_peer = sub_dg_peer.loc[sub_dg_peer.acc_calib.idxmax(), "config"]
    selected[f"DG-PA (peer={best_peer}, calib-sel)"] = eval_disagreement_peer(D, best_peer, te)[:2]

    # (a2) DG-PA (SC-1 disagreement, no free choices!)
    selected["DG-PA (SC-1 gate)"] = eval_disagreement_sc(D, te, k_sc=1)[:2]

    # (a3) DG-PA (SC-2 disagreement)
    selected["DG-PA (SC-2 gate)"] = eval_disagreement_sc(D, te, k_sc=2)[:2]

    # (b-d) Budget-constrained calib-selected CG-PA (pure advising: sc1_disagree or always_advise on GSM8K)
    pure_cg = sdf[sdf.family.isin(["CG-PA (sc1_disagree)", "CG-PA (always_advise)"])]
    for label, B in [("SPA @ <=100 J (calib-sel)", 100.0), ("SPA @ <=140 J (calib-sel)", 140.0)]:
        feas = pure_cg[pure_cg.E_calib <= B]
        row = feas.sort_values(["acc_calib", "E_calib"], ascending=[False, True]).iloc[0]
        gm = row.family.split("(")[1].rstrip(")")
        tau = float(row.config.split("=")[1])
        ok_t, E_t, f_t = eval_conf_plus_gsm(D, te, tau, gsm_mode=gm)
        selected[f"{label} [{gm}, tau={tau:.2f}]"] = (ok_t, E_t)

    # (e) Regime-Aware Coordinator (allows voting on low-w GSM8K + advising on high-w MCQ)
    rac_pool = sdf[sdf.family.isin(["CG-PA (sc1_vote11)", "CG-PA (always_vote11)", "CG-PA (sc1_disagree)", "CG-PA (always_advise)"])]
    for label, B in [("RAC @ <=100 J (calib-sel)", 100.0), ("RAC @ <=140 J (calib-sel)", 140.0), ("RAC @ <=175 J (calib-sel)", 175.0)]:
        feas = rac_pool[rac_pool.E_calib <= B]
        row = feas.sort_values(["acc_calib", "E_calib"], ascending=[False, True]).iloc[0]
        gm = row.family.split("(")[1].rstrip(")")
        tau = float(row.config.split("=")[1])
        ok_t, E_t, f_t = eval_conf_plus_gsm(D, te, tau, gsm_mode=gm)
        selected[f"{label} [{gm}, tau={tau:.2f}]"] = (ok_t, E_t)

    # Assemble test summary table (baselines + selected novel methods)
    all_methods = {}
    for k, (ok, E) in D["baselines"].items():
        all_methods[k] = (ok[te], E[te])
    all_methods.update(selected)

    t_rows = []
    for nm, (ok, E) in all_methods.items():
        lo, hi = boot(lambda idx: ok[idx].mean(), len(ok))
        t_rows.append(dict(method=nm, acc=ok.mean(), ci_lo=lo, ci_hi=hi, energy_J=E.mean(),
                           energy_x8b=E.mean() / all_methods["qwen3-8b alone"][1].mean(), n_items=len(ok)))
    tdf = pd.DataFrame(t_rows)
    table(tdf, "selective_advising_test")
    print("\n=== TEST SPLIT COMPARISON (ALL CALIB-SELECTED, HONEST ENERGY) ===")
    print(tdf.round(4).to_string(index=False))

    # Paired bootstrap tests of every novel method vs key references
    refs = ["qwen3-8b alone", "Escalation (X2)", "SC-3 (qwen3-8b)", "SC-5 (qwen3-8b)", "11-agent NP vote", "Debate (5 agents, 1R)"]
    p_rows = []
    for nm in selected:
        ok_m, E_m = all_methods[nm]
        for ref in refs:
            ok_r, E_r = all_methods[ref]
            d = ok_m - ok_r
            lo, hi = boot(lambda idx: d[idx].mean(), len(d))
            p_rows.append(dict(method=nm, reference=ref, diff=d.mean(), ci_lo=lo, ci_hi=hi,
                               sig_better=bool(lo > 0), energy_ratio=E_m.mean() / E_r.mean()))
    pdf = pd.DataFrame(p_rows)
    table(pdf, "selective_advising_paired")
    print("\n=== PAIRED BOOTSTRAP TESTS (NOVEL vs BASELINES, * = 95% CI > 0) ===")
    for nm, g in pdf.groupby("method", sort=False):
        print(f"\n-- {nm} --")
        print(g[["reference", "diff", "ci_lo", "ci_hi", "sig_better", "energy_ratio"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
