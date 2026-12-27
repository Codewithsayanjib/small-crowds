"""Shared helpers for the analyses: paths, bootstrap, correlation and tie handling.

Paths can be redirected with ANALYSIS_LOG, ANALYSIS_OUT and ANALYSIS_PROC.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261124
B = 1000  # bootstrap resamples
LETTERS = "ABCDEFGHIJ"
MCQ = ["mmlu_pro", "arc_challenge", "commonsense_qa", "hellaswag"]
DATASETS = MCQ + ["gsm8k"]

# result folder -> tables it holds
FOLDERS = {
    "main": """items_summary agents mechanisms mechanism_tests
        best_committee_by_budget call_energy advising_accuracy_energy advising_vs_sc5
        energy_rounds verification_asymmetry dgpa dgpa_paired_tests
        debater_transitions persuasion_curves distractor_resistance advising_predictions
        adviser_selection self_consistency self_consistency_tests debate
        debate_agents debate_tests escalation_sweep escalation_selected
        escalation_by_dataset cot_paired_tests direct_escalation""",
    "voting": """voting_rules voting_by_size voting_tests error_correlation
        error_correlation_tests correlation_aware_voting committee_predictions_basic committee_model_summary
        committee_predictions committee_prediction_error member_accuracy_predictions member_accuracy_summary
        committee_model_checks without_top_agent without_top_agent_summary openbookqa_agents
        openbookqa_committees openbookqa_model openbookqa_voting openbookqa_rules""",
    "bidding": """calibration delegation bidding_tests bid_shares
        incentive_effect openbookqa_bids openbookqa_system""",
    "extra": """router router_warmstart casa_calib casa_test
        casa_tests committee_design committee_design_summary selective_advising_sweep
        selective_advising_test selective_advising_paired offline_asymmetry offline_gated
        offline_gated_tests offline_corrvote offline_corrvote_tests pilot_checks""",
}
FOLDER_OF = {name: folder for folder, names in FOLDERS.items() for name in names.split()}


def log_path() -> Path:
    return Path(os.environ.get("ANALYSIS_LOG", ROOT / "data/processed/log.parquet"))


def proc_dir() -> Path:
    p = Path(os.environ.get("ANALYSIS_PROC", ROOT / "data/processed"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def table_path(name: str) -> Path:
    """Where a result table lives: results/<folder>/<name>.csv"""
    p = Path(os.environ.get("ANALYSIS_OUT", ROOT / "results")) / FOLDER_OF[name]
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{name}.csv"


def table(df: pd.DataFrame, name: str):
    f = table_path(name)
    df.to_csv(f, index=False)
    print(f"wrote {f} ({len(df)} rows)")


def load_log() -> pd.DataFrame:
    return pd.read_parquet(log_path())


def agents(log: pd.DataFrame) -> pd.DataFrame:
    """Agent table ordered by family, then size (the ordering used in every figure)."""
    a = log.groupby("agent_id")[["family", "params_b", "bits"]].first().reset_index()
    return a.sort_values(["family", "params_b", "bits"]).reset_index(drop=True)


def wide(log: pd.DataFrame, mode: str, col: str, split=None, datasets=None, agent_ids=None) -> pd.DataFrame:
    """items x agents matrix of `col` for one mode; rows = item_id."""
    x = log[log["mode"] == mode]
    if split:
        x = x[x.split == split]
    if datasets:
        x = x[x.dataset.isin(datasets)]
    w = x.pivot(index="item_id", columns="agent_id", values=col)
    if agent_ids is not None:
        w = w[list(agent_ids)]
    return w


def item_meta(log: pd.DataFrame) -> pd.DataFrame:
    return log.groupby("item_id")[["dataset", "split", "task_type", "n_options"]].first()


def boot(stat, n: int, b: int = B, seed: int = SEED):
    """Percentile bootstrap over items. stat(idx) -> float. Returns (lo, hi)."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(b)])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def phi_matrix(err: np.ndarray) -> np.ndarray:
    """Pairwise phi (= Pearson on binary) between columns; constant columns give NaN."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(err, rowvar=False)


def mean_offdiag(m: np.ndarray, idx) -> float:
    idx = list(idx)
    if len(idx) < 2:
        return 0.0
    s = m[np.ix_(idx, idx)]
    return float(np.nanmean(s[~np.eye(len(idx), dtype=bool)]))


def n_eff(k: int, rho: float) -> float:
    """Kish effective number of voters."""
    return k / (1 + (k - 1) * rho)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def tie_expect(score: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Per row: mean of `value` over the columns tied at the max of `score` (NaN scores ignored).
    This is the expected outcome of a uniformly random tie-break, computed exactly."""
    s = np.where(np.isnan(score), -np.inf, score)
    m = s.max(axis=1, keepdims=True)
    tied = (s == m) & np.isfinite(s)
    return (np.where(tied, value, 0.0)).sum(axis=1) / tied.sum(axis=1)


def pareto(points: pd.DataFrame, x="energy_J", y="acc") -> pd.Series:
    """True for points not dominated (lower-or-equal energy and higher-or-equal accuracy, one strict)."""
    e, a = points[x].to_numpy(), points[y].to_numpy()
    out = []
    for i in range(len(e)):
        dom = (e <= e[i]) & (a >= a[i]) & ((e < e[i]) | (a > a[i]))
        out.append(not dom.any())
    return pd.Series(out, index=points.index)
