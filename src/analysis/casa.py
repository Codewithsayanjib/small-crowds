"""CASA: Correlation-Aware Sequential Aggregation (extra analysis, not in the paper).

Agents are asked one at a time in a fixed order. After each answer, votes are scored with Nitzan-Paroush
weights discounted for redundancy (agents that tend to share wrong answers count less when they agree),
a per-step logistic model gives P(leader correct), and querying stops once that reaches tau.
All choices (order, tau) are made on the calibration split. --test evaluates once on the test split.

Outputs: casa_calib.csv (always); casa_test.csv, casa_tests.csv (with --test)
Usage: python -m src.analysis.casa [--test]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.analysis import vote_rules as V
from src.analysis.common import MCQ, SEED, boot, load_log, table, table_path

TOP = "qwen3-8b"
SETS = {"direct": MCQ, "cot": ["mmlu_pro", "arc_challenge", "gsm8k"]}
TAUS = list(np.round(np.arange(0.50, 0.951, 0.05), 2)) + [0.97, 0.99]
ORDERS = ["energy_asc", "acc_desc", "acc_per_J"]


def build(log, mode, split, agents_):
    """Per-dataset arrays for one split, plus energy and calibration-fitted weights / redundancy."""
    out = []
    for ds in SETS[mode]:
        T, C = V.arrays(log, mode, split, ds, agents_), V.arrays(log, mode, "calib", ds, agents_)
        x = log[(log["mode"] == mode) & (log.split == split) & (log.dataset == ds)]
        E = x.pivot(index="item_id", columns="agent_id", values="E_answer").reindex(
            index=T["items"], columns=agents_).to_numpy(float)
        K = 10.0 if ds == "gsm8k" else float(np.median(T["n_options"]))
        w = np.maximum(V.np_weights(C["correct"].mean(0), K), 0.0)
        cc, ok = C["codes"], C["correct"]
        A = len(agents_)
        s = np.zeros((A, A))
        for i in range(A):
            wrong = (~ok[:, i]) & (cc[:, i] >= 0)
            if wrong.sum() == 0:
                continue
            for j in range(A):
                if i != j:
                    s[i, j] = (cc[wrong, j] == cc[wrong, i]).mean()
        out.append(dict(ds=ds, T=T, E=np.nan_to_num(E, nan=0.0), w=w, s=s))
    return out


def trajectories(parts, order_idx, discount=True):
    """For every item and step k: leader code, correctness, features, cumulative energy."""
    feats, lead_ok, cumE = [], [], []
    for P in parts:
        T, w, s = P["T"], P["w"], P["s"]
        codes, gold, conf = T["codes"], T["gold"], np.nan_to_num(T["conf"], nan=0.5)
        N, O = codes.shape[0], T["O"]
        score = np.zeros((N, O))
        csum = np.zeros((N, O))
        cnt = np.zeros((N, O))
        tot = np.full(N, 1e-9)
        E = np.zeros(N)
        F, L, Ec = [], [], []
        for k, i in enumerate(order_idx):
            c = codes[:, i]
            has = c >= 0
            d = np.ones(N)
            if discount:
                red = np.zeros(N)
                for j in order_idx[:k]:
                    red += np.where(codes[:, j] == c, s[i, j], 0.0)
                d = 1.0 / (1.0 + red)
            wi = w[i] * d * has
            rows = np.where(has)[0]
            score[rows, c[rows]] += wi[rows]
            csum[rows, c[rows]] += conf[rows, i]
            cnt[rows, c[rows]] += 1
            tot += wi
            E += P["E"][:, i]
            tb = score + 1e-6 * csum
            tb[cnt == 0] = -np.inf
            lead = tb.argmax(1)
            srt = np.sort(np.where(np.isfinite(tb), score, 0.0), 1)
            s1, s2 = srt[:, -1], srt[:, -2]
            mconf = csum[np.arange(N), lead] / np.maximum(cnt[np.arange(N), lead], 1)
            none = ~np.isfinite(tb.max(1))
            F.append(np.c_[(s1 - s2) / tot, s1 / tot, mconf, none.astype(float)])
            L.append((lead == gold) & ~none)
            Ec.append(E.copy())
        feats.append(np.stack(F, 1))
        lead_ok.append(np.stack(L, 1))
        cumE.append(np.stack(Ec, 1))
    return np.concatenate(feats), np.concatenate(lead_ok), np.concatenate(cumE)


def fit_conf(F, Lok):
    models = []
    for k in range(F.shape[1]):
        y = Lok[:, k]
        if y.all() or (~y).all():
            models.append(float(y.mean()))
        else:
            models.append(LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(F[:, k], y))
    return models


def predict(models, F):
    return np.stack([np.full(len(F), m) if isinstance(m, float) else m.predict_proba(F[:, k])[:, 1]
                     for k, m in enumerate(models)], 1)


def run_policy(Phat, Lok, cumE, tau):
    K = Phat.shape[1]
    hit = Phat >= tau
    hit[:, -1] = True
    stop = hit.argmax(1)
    r = np.arange(len(stop))
    return Lok[r, stop].astype(float), cumE[r, stop], stop + 1


def order_for(parts_cal, agents_, how):
    acc = np.mean([P["T"]["correct"].mean(0) for P in parts_cal], 0)
    E = np.mean([P["E"].mean(0) for P in parts_cal], 0)
    key = {"energy_asc": E, "acc_desc": -acc, "acc_per_J": -acc / E}[how]
    return list(np.argsort(key, kind="stable"))


def select(log, mode, agents_, discount, budgets):
    cal = build(log, mode, "calib", agents_)
    rows, best = [], {}
    for how in ORDERS:
        oi = order_for(cal, agents_, how)
        F, Lok, cE = trajectories(cal, oi, discount)
        models = fit_conf(F, Lok)
        Ph = predict(models, F)
        for tau in TAUS:
            ok, E, n = run_policy(Ph, Lok, cE, tau)
            rows.append(dict(order=how, tau=tau, acc=ok.mean(), energy_J=E.mean(), mean_asked=n.mean()))
            for bn, B in budgets.items():
                if E.mean() <= B and (bn not in best or ok.mean() > best[bn]["acc"]):
                    best[bn] = dict(order=how, tau=tau, acc=ok.mean(), energy_J=E.mean(), oi=oi, models=models)
    return pd.DataFrame(rows), best


def baselines(log, mode, split, agents_all, t_esc):
    """qwen3-8b alone and escalation, item-aligned with build() order."""
    ok_top, E_top, ok_esc, E_esc = [], [], [], []
    for P in build(log, mode, split, agents_all):
        T = P["T"]
        t = agents_all.index(TOP)
        vote_ok = V.plurality(T, list(range(len(agents_all))), weights=P["w"] if P["ds"] != "gsm8k" else None,
                              tb=T["conf"]) == T["gold"]
        esc = ~(T["conf"][:, t] >= t_esc)
        ok_top.append(T["correct"][:, t].astype(float))
        E_top.append(P["E"][:, t])
        ok_esc.append(np.where(esc, vote_ok, T["correct"][:, t]).astype(float))
        E_esc.append(P["E"][:, t] + np.where(esc, np.delete(P["E"], t, 1).sum(1), 0.0))
    return [np.concatenate(v) for v in (ok_top, E_top, ok_esc, E_esc)]


def evaluate(log, mode, agents_, sel, discount):
    te = build(log, mode, "test", agents_)
    F, Lok, cE = trajectories(te, sel["oi"], discount)
    ok, E, n = run_policy(predict(sel["models"], F), Lok, cE, sel["tau"])
    return ok, E, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="evaluate the calibration-selected policies on test (once)")
    a = ap.parse_args()
    log = load_log()
    allA = sorted(log.agent_id.unique())
    small = [x for x in allA if x != TOP]
    esc_t = pd.read_csv(table_path("escalation_selected")).set_index("mode").t_selected_on_calib
    cal_rows, test_rows, tests = [], [], []
    for mode in SETS:
        cal_top = build(log, mode, "calib", allA)
        t = allA.index(TOP)
        E8 = float(np.concatenate([P["E"][:, t] for P in cal_top]).mean())
        budgets = {"B1": E8, "B2": 2 * E8}
        variants = {"casa_full": (allA, True), "casa_small": (small, True), "ablation_nodiscount": (allA, False)}
        sels = {}
        for vn, (ag, disc) in variants.items():
            grid, best = select(log, mode, ag, disc, budgets)
            cal_rows.append(grid.assign(mode=mode, variant=vn))
            sels[vn] = best
            for bn, b in best.items():
                print(f"[calib] {mode:6s} {vn:20s} {bn}: order={b['order']} tau={b['tau']} acc={b['acc']:.4f} "
                      f"E={b['energy_J']:.1f} J (budget {budgets[bn]:.1f})")
        if not a.test:
            continue
        ok8, E8t, okX, EX = baselines(log, mode, "test", allA, float(esc_t[mode]))
        res = {}
        for vn, (ag, disc) in variants.items():
            for bn, b in sels[vn].items():
                ok, E, n = evaluate(log, mode, ag, b, disc)
                res[(vn, bn)] = ok
                test_rows.append(dict(mode=mode, variant=vn, budget=bn, order=b["order"], tau=b["tau"], acc=ok.mean(),
                                      energy_J=E.mean(), mean_asked=n.mean(), acc_8b=ok8.mean(), E_8b=E8t.mean(),
                                      acc_esc=okX.mean(), E_esc=EX.mean(), n_items=len(ok)))

        def diff(x, y, name, rule):
            if x is None:
                return
            d = x - y
            lo, hi = boot(lambda i: d[i].mean(), len(d))
            tests.append(dict(mode=mode, hypothesis=name, diff=d.mean(), ci_lo=lo, ci_hi=hi, rule=rule))
        g = res.get
        diff(g(("casa_full", "B2")), okX, "C1 casa_full@B2 - escalation", "ci_lo>0")
        diff(g(("casa_full", "B1")), ok8, "C2 casa_full@B1 - qwen3-8b", "ci_lo>-0.01")
        diff(g(("casa_small", "B1")), ok8, "C3 casa_small@B1 - qwen3-8b", "ci_lo>-0.01")
        diff(g(("casa_full", "B2")), g(("ablation_nodiscount", "B2")), "C4 casa_full@B2 - no discount", "ci_lo>0")
    table(pd.concat(cal_rows, ignore_index=True), "casa_calib")
    if a.test:
        tr, tt = pd.DataFrame(test_rows), pd.DataFrame(tests)
        table(tr, "casa_test")
        table(tt, "casa_tests")
        pd.set_option("display.width", 200)
        print(tr.round(4).to_string(index=False))
        print(tt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
