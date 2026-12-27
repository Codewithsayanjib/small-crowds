"""Disagreement-Gated Peer Advising (DG-PA) and all five advising setups,
costed with the controlled single-session energy benchmark (data/raw/energy_sbs).

Evaluates strictly out-of-sample (calib -> test, N=1,206 CoT test items):
  1. Verification Asymmetry (alpha_adopt, beta_mislead, ratio, self_fix, rescue rate,
     shared-distractor survival) across all 5 advising setups:
       self, samefam, cross2, cross4, judge4b.
  2. Disagreement-Gated Peer Advising (DG-PA) for every advising setup:
       - Peer-sentinel DG-PA (sentinel selected on calib from the setup's advisers;
         reuses sentinel's CoT on disagreement -> only calls remaining adviser(s) + revision).
       - Unanimous-skip advising (all advisers run; judge skips revision if all agree with judge).
       - SC-1 / SC-2 disagreement gate -> 2-adviser (samefam / cross2) or 4-adviser (cross4).
  3. Controlled same-session energy & latency from call_energy.csv + paired bootstrap
     tests against alone, SC-3, SC-5, same-team vote, full advising, and 11-agent NP vote.

Outputs:
  results/main/verification_asymmetry.csv
  results/main/dgpa.csv
  results/main/dgpa_paired_tests.csv

Usage: python -m src.analysis.dgpa
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

from src.analysis.common import ROOT, boot, load_log, table, table_path
from src.analysis.verification_asymmetry import norm_pred
from src.analysis.self_consistency import vote
from src.common.energy import read_parts

J8, J4 = "qwen3-8b", "qwen3-4b-8bit"
F4 = ["gemma3-4b", "smollm3-3b", "llama3.2-3b", "phi4-mini"]

SETUPS = {
    "self":    dict(judge=J8, source="sc",  peers=["sc1", "sc2", "sc3", "sc4"], rev_call=(J8, "adv_self"),    raw="advise/self"),
    "samefam": dict(judge=J8, source="cot", peers=["qwen3-4b", J4],            rev_call=(J8, "adv_samefam"), raw="advise/samefam"),
    "cross2":  dict(judge=J8, source="cot", peers=["llama3.2-3b", J4],         rev_call=(J8, "adv_cross2"),  raw="advise/cross"),
    "cross4":  dict(judge=J8, source="cot", peers=F4,                          rev_call=(J8, "adv_cross4"),  raw=f"debate/{J8}"),
    "judge4b": dict(judge=J4, source="cot", peers=F4,                          rev_call=(J4, "adv_judge4b"), raw="advising/judge_4b8bit"),
}


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    log = load_log()
    items = pd.read_parquet(ROOT / "data/processed/items.parquet").set_index("item_id")
    ce = pd.read_csv(table_path("call_energy")).set_index(["agent_id", "call"])
    E_call = ce["E"].to_dict()
    L_call = ce["latency"].to_dict()

    cot = log[log["mode"] == "cot"]
    ids = np.sort(cot[cot.agent_id == J8].item_id.unique())
    meta = items.loc[ids, ["dataset", "split", "task_type", "gold_letter", "gold_number"]]
    gsm = (meta.task_type == "gsm8k").to_numpy()
    ca = (meta.split == "calib").to_numpy()
    te = (meta.split == "test").to_numpy()

    C0 = cot.pivot(index="item_id", columns="agent_id", values="correct").reindex(ids).astype(bool)
    P0_raw = cot.pivot(index="item_id", columns="agent_id", values="pred").reindex(ids)
    P0 = pd.DataFrame({a: [norm_pred(v, g) for v, g in zip(P0_raw[a], gsm)] for a in P0_raw.columns}, index=ids)

    sc = read_parts(ROOT / f"data/raw/sc/{J8}")
    sc_c = sc.pivot(index="item_id", columns="sample", values="correct").reindex(ids).astype(bool)
    sc_p_raw = sc.pivot(index="item_id", columns="sample", values="pred").reindex(ids)
    sc_p = pd.DataFrame({f"sc{j}": [norm_pred(v, g) for v, g in zip(sc_p_raw[j], gsm)] for j in [1, 2, 3, 4]}, index=ids)
    sc_c = sc_c.rename(columns={j: f"sc{j}" for j in [1, 2, 3, 4]})

    # Load all 5 advising round-1 outcomes
    R1_ok, R1_pr = {}, {}
    for nm, sp in SETUPS.items():
        x = read_parts(ROOT / "data/raw" / sp["raw"]).drop_duplicates("item_id").set_index("item_id").reindex(ids)
        assert x["correct"].notna().all(), f"missing rows in {nm}"
        R1_ok[nm] = x["correct"].to_numpy(bool)
        R1_pr[nm] = np.array([norm_pred(v, g) for v, g in zip(x["pred"], gsm)], dtype=object)

    # 1. Verification Asymmetry across all 5 setups (test split)
    asym_rows = []
    for nm, sp in SETUPS.items():
        j = sp["judge"]
        r0 = C0[j].to_numpy(bool)[te]
        r1 = R1_ok[nm][te]
        if sp["source"] == "sc":
            pok = sc_c[sp["peers"]].to_numpy(bool)[te]
            ppr = sc_p[sp["peers"]].to_numpy(object)[te]
        else:
            pok = C0[sp["peers"]].to_numpy(bool)[te]
            ppr = P0[sp["peers"]].to_numpy(object)[te]

        any_r = pok.any(axis=1)
        any_w = (~pok).any(axis=1)
        w_hr = (~r0) & any_r
        r_hw = r0 & any_w
        w_nr = (~r0) & (~any_r)

        def rate_ci(num_m, den_m):
            def f(idx):
                d = den_m[idx].sum()
                return num_m[idx].sum() / d if d > 0 else np.nan
            v = f(np.arange(len(num_m)))
            lo, hi = boot(f, len(num_m))
            return v, lo, hi

        a_v, a_lo, a_hi = rate_ci(w_hr & r1, w_hr)
        b_v, b_lo, b_hi = rate_ci(r_hw & (~r1), r_hw)
        sf_v, _, _ = rate_ci(w_nr & r1, w_nr)

        # Shared-distractor outvoting survival (when judge is right in R0 and wrong peers strictly outvote right answers)
        outv_mask = np.zeros(len(r0), bool)
        for i in range(len(r0)):
            if not r0[i]:
                continue
            w_ans = [ppr[i, k] for k in range(pok.shape[1]) if (not pok[i, k]) and (ppr[i, k] is not None)]
            if not w_ans:
                continue
            max_shared = max(Counter(w_ans).values())
            n_r_tot = 1 + int(pok[i].sum())
            if max_shared > n_r_tot:
                outv_mask[i] = True
        surv_outv = float(r1[outv_mask].mean()) if outv_mask.sum() > 0 else np.nan

        asym_rows.append(dict(
            setup=nm, judge=j, n_advisers=len(sp["peers"]),
            acc_r0=100 * r0.mean(), acc_r1=100 * r1.mean(), gain_pp=100 * (r1.mean() - r0.mean()),
            n_w2r=int(((~r0) & r1).sum()), n_r2w=int((r0 & (~r1)).sum()),
            rescue_rate=any_r[~r0].mean(),
            alpha_adopt=a_v, alpha_lo=a_lo, alpha_hi=a_hi,
            beta_mislead=b_v, beta_lo=b_lo, beta_hi=b_hi,
            asym_ratio=a_v / b_v if b_v > 0 else np.inf,
            self_fix=sf_v,
            n_outvoted_distractor=int(outv_mask.sum()),
            outvoted_survival=surv_outv,
            switched=float((R1_pr[nm][te] != P0[j].to_numpy(object)[te]).mean()),
        ))
    adf = pd.DataFrame(asym_rows)
    table(adf, "verification_asymmetry")
    print("\n=== 1. VERIFICATION ASYMMETRY ACROSS ALL 5 ADVISING SETUPS (TEST, N=1,206) ===")
    print(adf[["setup", "judge", "n_advisers", "acc_r0", "acc_r1", "gain_pp", "rescue_rate",
               "alpha_adopt", "beta_mislead", "asym_ratio", "self_fix", "n_outvoted_distractor",
               "outvoted_survival"]].round(3).to_string(index=False))

    # 2. Evaluate Baselines + Full Advising + Disagreement-Gated Peer Advising (DG-PA) on sbs energy scale
    def score_vote_list(mat_obj):
        out = np.zeros(len(ids), float)
        for i in range(len(ids)):
            w = vote(mat_obj[i])
            it = meta.iloc[i]
            if w is None:
                out[i] = 0.0
            elif gsm[i]:
                out[i] = float(abs(float(w) - it.gold_number) < 1e-6)
            else:
                out[i] = float(w == it.gold_letter)
        return out

    sc3_ok = score_vote_list(np.column_stack([P0[J8].to_numpy(object), sc_p["sc1"].to_numpy(object), sc_p["sc2"].to_numpy(object)]))
    sc5_ok = score_vote_list(np.column_stack([P0[J8].to_numpy(object)] + [sc_p[f"sc{k}"].to_numpy(object) for k in [1, 2, 3, 4]]))
    E_sc3 = E_call[(J8, "cot")] + 2 * E_call[(J8, "sc")]
    E_sc5 = E_call[(J8, "cot")] + 4 * E_call[(J8, "sc")]
    L_sc3 = L_call[(J8, "cot")] + 2 * L_call[(J8, "sc")]
    L_sc5 = L_call[(J8, "cot")] + 4 * L_call[(J8, "sc")]

    methods = {}  # name -> (ok_test, E_sbs_J, L_sbs_s, frac_advised, note)
    methods["alone 8b"] = (C0[J8].to_numpy(float)[te], E_call[(J8, "cot")], L_call[(J8, "cot")], 0.0, "baseline")
    methods["SC-3 vote"] = (sc3_ok[te], E_sc3, L_sc3, 0.0, "baseline")
    methods["SC-5 vote"] = (sc5_ok[te], E_sc5, L_sc5, 0.0, "baseline")
    methods["alone 4b"] = (C0[J4].to_numpy(float)[te], E_call[(J4, "cot")], L_call[(J4, "cot")], 0.0, "baseline")

    # Same-team votes & full advising
    for nm, sp in SETUPS.items():
        j = sp["judge"]
        ej, lj = E_call[(j, "cot")], L_call[(j, "cot")]
        erev, lrev = E_call[sp["rev_call"]], L_call[sp["rev_call"]]
        if sp["source"] == "sc":
            ep = 4 * E_call[(J8, "sc")]
            lp = 4 * L_call[(J8, "sc")]
        else:
            ep = sum(E_call[(p, "cot")] for p in sp["peers"])
            lp = sum(L_call[(p, "cot")] for p in sp["peers"])
            # Same-team vote
            team = [j] + sp["peers"]
            vok = score_vote_list(P0[team].to_numpy(object))
            methods[f"vote {nm}"] = (vok[te], ej + ep, lj + lp, 0.0, f"plurality of {len(team)}")
        methods[f"full {nm}"] = (R1_ok[nm].astype(float)[te], ej + ep + erev, lj + lp + lrev, 1.0, "always advise")

        # (a) Unanimous-skip advising: run judge + all peers; skip revision if all peers agree with judge
        pj_t = P0[j].to_numpy(object)[te]
        if sp["source"] == "sc":
            pp_t = sc_p[sp["peers"]].to_numpy(object)[te]
        else:
            pp_t = P0[sp["peers"]].to_numpy(object)[te]
        any_dis = np.any((pp_t != pj_t[:, None]) | pd.isna(pp_t) | pd.isna(pj_t[:, None]), axis=1)
        ok_skip = np.where(any_dis, R1_ok[nm].astype(float)[te], C0[j].to_numpy(float)[te])
        f_skip = any_dis.mean()
        methods[f"skip-unanimous {nm}"] = (ok_skip, ej + ep + f_skip * erev, lj + lp + f_skip * lrev, f_skip, "skip rev if unanimous")

        # (b) Peer-sentinel DG-PA (for cot-peer setups): pick best sentinel on CALIB, evaluate on TEST!
        if sp["source"] == "cot":
            best_s = None
            for sent in sp["peers"]:
                rem = [p for p in sp["peers"] if p != sent]
                pj_c = P0[j].to_numpy(object)[ca]
                ps_c = P0[sent].to_numpy(object)[ca]
                dis_c = (pj_c != ps_c) | pd.isna(pj_c) | pd.isna(ps_c)
                ok_c = np.where(dis_c, R1_ok[nm].astype(float)[ca], C0[j].to_numpy(float)[ca]).mean()
                E_c = ej + E_call[(sent, "cot")] + dis_c.mean() * (sum(E_call[(p, "cot")] for p in rem) + erev)
                cand = (ok_c, -E_c, sent)
                if best_s is None or cand > best_s:
                    best_s = cand
            # Also explicitly evaluate every sentinel (and specifically the cheapest sentinel) for 2-adviser setups
            sent_list = [best_s[2]]
            cheapest = min(sp["peers"], key=lambda p: E_call[(p, "cot")])
            if cheapest not in sent_list:
                sent_list.append(cheapest)
            for sent in sent_list:
                rem = [p for p in sp["peers"] if p != sent]
                ps_t = P0[sent].to_numpy(object)[te]
                dis_t = (pj_t != ps_t) | pd.isna(pj_t) | pd.isna(ps_t)
                ok_dg = np.where(dis_t, R1_ok[nm].astype(float)[te], C0[j].to_numpy(float)[te])
                f_dg = dis_t.mean()
                E_dg = ej + E_call[(sent, "cot")] + f_dg * (sum(E_call[(p, "cot")] for p in rem) + erev)
                L_dg = lj + L_call[(sent, "cot")] + f_dg * (sum(L_call[(p, "cot")] for p in rem) + lrev)
                tag = "calib-sel" if sent == best_s[2] else "cheapest"
                methods[f"DG-PA {nm} (sent={sent}, {tag})"] = (ok_dg, E_dg, L_dg, f_dg, f"sentinel={sent}")

        # (c) SC-1 disagreement gate (for qwen3-8b setups): run 8b + 1 SC chain; only on disagreement summon peers + revise
        if j == J8 and sp["source"] == "cot":
            ps1_t = sc_p["sc1"].to_numpy(object)[te]
            dis_s1 = (pj_t != ps1_t) | pd.isna(pj_t) | pd.isna(ps1_t)
            ok_s1 = np.where(dis_s1, R1_ok[nm].astype(float)[te], C0[j].to_numpy(float)[te])
            f_s1 = dis_s1.mean()
            E_s1 = ej + E_call[(J8, "sc")] + f_s1 * (ep + erev)
            L_s1 = lj + L_call[(J8, "sc")] + f_s1 * (lp + lrev)
            methods[f"DG-PA {nm} (SC-1 gate)"] = (ok_s1, E_s1, L_s1, f_s1, "SC-1 disagreement")

            ps2_t = sc_p["sc2"].to_numpy(object)[te]
            dis_s2 = dis_s1 | (pj_t != ps2_t) | pd.isna(ps2_t)
            ok_s2 = np.where(dis_s2, R1_ok[nm].astype(float)[te], C0[j].to_numpy(float)[te])
            f_s2 = dis_s2.mean()
            E_s2 = ej + 2 * E_call[(J8, "sc")] + f_s2 * (ep + erev)
            L_s2 = lj + 2 * L_call[(J8, "sc")] + f_s2 * (lp + lrev)
            methods[f"DG-PA {nm} (SC-2 gate)"] = (ok_s2, E_s2, L_s2, f_s2, "SC-2 disagreement")

    # Summary table
    srows = []
    ds_te = meta.dataset.to_numpy()[te]
    for nm, (ok, E, L, f, note) in methods.items():
        lo, hi = boot(lambda i: 100 * ok[i].mean(), len(ok))
        srows.append(dict(
            method=nm, acc=100 * ok.mean(), ci_lo=lo, ci_hi=hi,
            E_sbs_J=E, E_vs_sc5=E / E_sc5, E_vs_8b=E / E_call[(J8, "cot")],
            latency_s=L, frac_advised=f,
            arc=100 * ok[ds_te == "arc_challenge"].mean(),
            gsm8k=100 * ok[ds_te == "gsm8k"].mean(),
            mmlu_pro=100 * ok[ds_te == "mmlu_pro"].mean(),
            note=note,
        ))
    sdf = pd.DataFrame(srows)
    table(sdf, "dgpa")
    print("\n=== 2. UNIFIED DG-PA & ADVISING COMPARISON (TEST N=1,206, CONTROLLED SBS ENERGY) ===")
    print(sdf[["method", "acc", "E_sbs_J", "E_vs_sc5", "latency_s", "frac_advised", "arc", "gsm8k", "mmlu_pro"]]
          .round(2).to_string(index=False))

    # Paired bootstrap tests for key DG-PA & full advising methods vs baselines
    prows = []
    targets = [k for k in methods if k.startswith("DG-PA") or k.startswith("skip-unanimous") or k.startswith("full ")]
    refs = ["alone 8b", "SC-3 vote", "SC-5 vote", "vote samefam", "vote cross2", "vote cross4", "alone 4b", "vote judge4b"]
    for a in targets:
        oka, Ea, _, _, _ = methods[a]
        for b in refs:
            if ("judge4b" in a and b in ("vote samefam", "vote cross2", "vote cross4")) or \
               ("judge4b" not in a and b in ("alone 4b", "vote judge4b")):
                continue
            if b.startswith("vote ") and b.split()[1] not in a:
                continue
            okb, Eb, _, _, _ = methods[b]
            d = 100 * (oka - okb)
            lo, hi = boot(lambda i: d[i].mean(), len(d))
            prows.append(dict(method=a, reference=b, diff_pp=d.mean(), ci_lo=lo, ci_hi=hi,
                              sig_better=bool(lo > 0), E_ratio=Ea / Eb))
    pdf = pd.DataFrame(prows)
    table(pdf, "dgpa_paired_tests")
    print("\n=== 3. KEY PAIRED TESTS (DG-PA vs SC-5 & SC-3 & ALONE 8B) ===")
    key_p = pdf[pdf.method.str.startswith("DG-PA") & pdf.reference.isin(["alone 8b", "SC-3 vote", "SC-5 vote", "alone 4b", "vote judge4b"])]
    print(key_p.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
