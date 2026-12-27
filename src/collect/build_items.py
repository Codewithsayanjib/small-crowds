"""Build data/processed/items.parquet (one row per item) and results/main/items_summary.csv.

Usage: python -m src.collect.build_items [--seed 20261124]
"""
import argparse
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from datasets import load_dataset  # noqa: E402

LETTERS = "ABCDEFGHIJ"
SEED = 20261124


def _rows_mmlu_pro(rng):
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test").to_pandas()
    cats = sorted(ds["category"].unique())
    # 1,500 split as evenly as possible over categories (remainder to first cats alphabetically)
    base, rem = divmod(1500, len(cats))
    out = []
    for i, c in enumerate(cats):
        sub = ds[ds["category"] == c]
        n = base + (1 if i < rem else 0)
        pick = sub.iloc[rng.choice(len(sub), size=min(n, len(sub)), replace=False)]
        for _, r in pick.iterrows():
            opts = [str(o) for o in r["options"]]
            out.append(dict(item_id=f"mmlupro_{r['question_id']}", dataset="mmlu_pro", subject=c,
                            question=r["question"], options=opts, gold_letter=r["answer"]))
    return out


def _rows_arc():
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    out = []
    for r in ds:
        labels = list(r["choices"]["label"])
        gold = r["answerKey"]
        if labels[0].isdigit():  # normalise 1-4 -> A-D
            gold = LETTERS[labels.index(gold)]
        else:
            gold = LETTERS[labels.index(gold)]  # also re-index in case labels skip letters
        out.append(dict(item_id=f"arc_{r['id']}", dataset="arc_challenge", subject="science",
                        question=r["question"], options=list(r["choices"]["text"]), gold_letter=gold))
    return out


def _rows_csqa():
    ds = load_dataset("tau/commonsense_qa", split="validation")
    out = []
    for r in ds:
        labels = list(r["choices"]["label"])
        out.append(dict(item_id=f"csqa_{r['id']}", dataset="commonsense_qa", subject=r["question_concept"] or "",
                        question=r["question"], options=list(r["choices"]["text"]),
                        gold_letter=LETTERS[labels.index(r["answerKey"])]))
    return out


def _clean_hs(t):
    t = re.sub(r"\[.*?\]", "", t)  # wikihow artefacts like [header]
    return re.sub(r"\s+", " ", t).strip()


def _rows_hellaswag(rng):
    ds = load_dataset("Rowan/hellaswag", split="validation")
    idx = rng.choice(len(ds), size=1000, replace=False)
    out = []
    for i in sorted(idx):
        r = ds[int(i)]
        out.append(dict(item_id=f"hellaswag_{int(i):05d}", dataset="hellaswag", subject=r["activity_label"],
                        question=_clean_hs(r["ctx"]), options=[_clean_hs(e) for e in r["endings"]],
                        gold_letter=LETTERS[int(r["label"])]))
    return out


def _rows_gsm8k(rng):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = rng.choice(len(ds), size=500, replace=False)
    out = []
    for i in sorted(idx):
        r = ds[int(i)]
        num = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append(dict(item_id=f"gsm8k_{int(i):04d}", dataset="gsm8k", subject="math",
                        question=r["question"], options=[], gold_number=float(num)))
    return out


def build(seed=SEED):
    rng = np.random.default_rng(seed)
    rows = _rows_mmlu_pro(rng) + _rows_arc() + _rows_csqa() + _rows_hellaswag(rng) + _rows_gsm8k(rng)
    df = pd.DataFrame(rows)
    df["task_type"] = np.where(df.dataset == "gsm8k", "gsm8k", "mcq")
    df["n_options"] = df.options.apply(len)
    df["gold_letter"] = df.get("gold_letter").where(df.task_type == "mcq", None)
    if "gold_number" not in df:
        df["gold_number"] = np.nan

    # CoT subset: 500 MMLU-Pro + 500 ARC at random
    df["cot_subset"] = False
    for ds_name in ["mmlu_pro", "arc_challenge"]:
        ids = df.index[df.dataset == ds_name].to_numpy()
        df.loc[rng.choice(ids, size=500, replace=False), "cot_subset"] = True
    df.loc[df.dataset == "gsm8k", "cot_subset"] = True  # all GSM8K get CoT

    # 20% calib / 80% test, stratified within dataset by subject (MMLU-Pro category) else plain
    df["split"] = "test"
    for ds_name, g in df.groupby("dataset"):
        strata = g.groupby("subject") if ds_name == "mmlu_pro" else [(None, g)]
        for _, s in strata:
            n_cal = int(round(0.2 * len(s)))
            df.loc[rng.choice(s.index.to_numpy(), size=n_cal, replace=False), "split"] = "calib"
    cols = ["item_id", "dataset", "subject", "question", "options", "n_options", "gold_letter",
            "gold_number", "task_type", "cot_subset", "split"]
    return df[cols].reset_index(drop=True)


def check(df):
    exp = {"mmlu_pro": 1500, "arc_challenge": 1172, "commonsense_qa": 1221, "hellaswag": 1000, "gsm8k": 500}
    errs = []
    for k, v in exp.items():
        n = int((df.dataset == k).sum())
        tol = 0 if k in ("mmlu_pro", "hellaswag", "gsm8k") else 5
        if abs(n - v) > tol:
            errs.append(f"{k}: {n} != {v}")
    if df.item_id.duplicated().any():
        errs.append("duplicate item_id")
    mcq = df[df.task_type == "mcq"]
    if mcq.gold_letter.isna().any():
        errs.append("null MCQ gold")
    bad = mcq.apply(lambda r: LETTERS.index(r.gold_letter) >= r.n_options, axis=1)
    if bad.any():
        errs.append(f"{bad.sum()} MCQ gold out of option range")
    if df[df.task_type == "gsm8k"].gold_number.isna().any():
        errs.append("null GSM8K gold")
    if (mcq.n_options < 2).any():
        errs.append("MCQ with <2 options")
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    df = build(a.seed)
    errs = check(df)
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/main").mkdir(parents=True, exist_ok=True)
    df.to_parquet(ROOT / "data/processed/items.parquet", index=False)
    t0 = pd.crosstab(df.dataset, df.split, margins=True, margins_name="total")
    t0["cot_subset"] = df.groupby("dataset").cot_subset.sum().reindex(t0.index).fillna(df.cot_subset.sum()).astype(int)
    t0.to_csv(ROOT / "results/main/items_summary.csv")
    print(t0)
    print("CHECK:", "PASS" if not errs else "FAIL " + "; ".join(errs))
    raise SystemExit(1 if errs else 0)


if __name__ == "__main__":
    main()
