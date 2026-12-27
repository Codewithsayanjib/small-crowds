"""Write config/experiment.yaml (models + revisions, prompts verbatim, decoding, seeds,
item ids + splits + cot_subset, items.parquet sha256). Refuses to overwrite an existing experiment.yaml.

Usage: python -m src.collect.write_experiment_config
"""
import argparse
import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from src.common import prompts as P

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "config/experiment.yaml"


def prompt_dict():
    return dict(DIRECT_INSTR=P.DIRECT_INSTR, DIRECT_PREFILL=P.DIRECT_PREFILL, BID_NEUTRAL=P.BID_NEUTRAL,
                BID_INCENTIVE=P.BID_INCENTIVE, BID_EXAMPLE=P.BID_EXAMPLE, BID_PREFILL=P.BID_PREFILL,
                COT_MCQ=P.COT_MCQ, COT_GSM8K=P.COT_GSM8K)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    items_p = ROOT / "data/processed/items.parquet"
    items = pd.read_parquet(items_p)
    cfg = dict(
        written_on=str(date.today()),
        seed=20261124,
        items_parquet_sha256=hashlib.sha256(items_p.read_bytes()).hexdigest(),
        agents=yaml.safe_load(open(ROOT / "config/models.yaml"))["agents"],
        prompts=prompt_dict(),
        prompt_format="Question: {q}\\n\\nOptions:\\nA. ...\\n\\n{instruction}; bid user turn = '{BID_*} {BID_EXAMPLE}', "
                      "assistant prefill BID_PREFILL; direct prefill DIRECT_PREFILL; own chat template per agent; "
                      "enable_thinking=False for qwen+smollm; gemma EOS += <end_of_turn>",
        decoding=dict(temperature=0.0, bid_max_tokens=6, cot_max_tokens=320, direct="one forward pass, "
                      "logsumexp over token ids of 'L' and ' L', softmax over valid letters"),
        block_size=50,
        calls=["direct", "bid_neutral", "bid_incentive", "cot"],
        call_items=dict(direct="task_type==mcq", bid_neutral="all", bid_incentive="all", cot="cot_subset"),
        item_ids=items.item_id.tolist(),
        splits={s: items.item_id[items.split == s].tolist() for s in ["calib", "test"]},
        cot_subset_ids=items.item_id[items.cot_subset].tolist(),
    )
    with open(OUT, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, width=200, allow_unicode=True)
    print(f"wrote {OUT}: {len(cfg['agents'])} agents, {len(cfg['item_ids'])} items")


if __name__ == "__main__":
    main()
