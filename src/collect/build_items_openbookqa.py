"""OpenBookQA items, main config, test + validation (1,000 items).

Same item schema as items.parquet; stratified-by-source 20% calib / 80% test split, seed 20261124.
Output: data/processed/items_obqa.parquet
Usage: python -m src.collect.build_items_openbookqa
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from datasets import load_dataset  # noqa: E402

LETTERS = "ABCDEFGHIJ"
SEED = 20261124


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows = []
    for split in ["test", "validation"]:
        for r in load_dataset("allenai/openbookqa", "main", split=split):
            labels = list(r["choices"]["label"])
            rows.append(dict(item_id=f"obqa_{r['id']}", dataset="openbookqa", subject=split,
                             question=r["question_stem"], options=list(r["choices"]["text"]),
                             gold_letter=LETTERS[labels.index(r["answerKey"])]))
    df = pd.DataFrame(rows)
    df["n_options"] = df.options.map(len)
    df["gold_number"] = np.nan
    df["task_type"] = "mcq"
    df["cot_subset"] = False
    rng = np.random.default_rng(SEED)
    df["split"] = "test"
    for _, g in df.groupby("subject"):
        cal = rng.choice(g.index.to_numpy(), size=round(0.2 * len(g)), replace=False)
        df.loc[cal, "split"] = "calib"
    assert df.item_id.is_unique and len(df) == 1000 and (df.n_options == 4).all()
    out = ROOT / "data/processed/items_obqa.parquet"
    df.to_parquet(out, index=False)
    print(df.groupby("split").size().to_dict(), "->", out)


if __name__ == "__main__":
    main()
