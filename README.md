<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img alt="Ten small language models each give an answer. A strong judge reads them and decides." src="assets/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-257de0">
  <img alt="Runs on Apple Silicon with MLX" src="https://img.shields.io/badge/models-MLX%20on%20Apple%20Silicon-f47230">
  <img alt="Analysis runs on any computer" src="https://img.shields.io/badge/analysis-any%20computer-00b894">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-6a4ce2"></a>
</p>

<p align="center">
  <a href="#how-dg-pa-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#whats-in-the-repository">Files</a> ·
  <a href="#run-the-models-yourself">Run the models</a>
</p>

Several small language models fit on one laptop. How should they work together, and what does it cost in energy?

We ran eleven models (0.6 to 8.2 billion parameters, five families) on 6,393 questions from six benchmarks and measured the energy of over 235,000 calls. Voting and bidding struggle to beat the strongest model, because the models share their mistakes and weak models are overconfident. **Advising works better:** the strong model reads what its peers say, then decides for itself.

## How DG-PA works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dgpa-dark.svg">
  <img alt="The judge and one sentinel answer first. If they agree, stop. If they disagree, the remaining peers advise and the judge decides." src="assets/dgpa-light.svg" width="100%">
</picture>

Two models answer first. If they agree, that is the answer. Only when they disagree are the other peers run, and the judge answers again after reading them. The percentages are for the main team in the results below.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img alt="DG-PA reaches 81.4% at 116.4 joules per question. Five-chain self-consistency reaches 79.9% at 233.5 joules." src="assets/results-light.svg" width="100%">
</picture>

<br>

| Method | Accuracy | Energy per question | Energy vs. self-consistency (5 chains) |
|:--|--:|--:|--:|
| Qwen3 8B alone | 78.5% | 46.6 J | 0.20× |
| Same team, voting | 79.4% | 125.8 J | 0.54× |
| Self-consistency, 5 chains | 79.9% | 233.5 J | 1.00× |
| **DG-PA** | **81.4%** | **116.4 J** | **0.50×** |
| **DG-PA, two-sample gate** | **82.0%** | **165.8 J** | **0.71×** |
| DG-PA with a 4B judge | 79.9% | 144.6 J | 0.62× |

DG-PA beats voting by the same team in all four teams tested, by 1.6 to 3.6 points, with 7% to 20% less energy. Every setup, with confidence intervals, is in [`results/main/dgpa.csv`](results/main/dgpa.csv) and [`results/main/dgpa_paired_tests.csv`](results/main/dgpa_paired_tests.csv).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/asymmetry-dark.svg">
  <img alt="A judge with four advisers takes correct advice 35.3% of the time and is misled 2.8% of the time." src="assets/asymmetry-light.svg" width="100%">
</picture>

These rates are for Qwen3 8B reading four peers from other families. When a shared wrong answer outvotes it, it still stays right on 85.3% of those questions.

## Quick start

You don't need the models or a Mac to reproduce the results. The answers and energy readings are included.

```bash
git clone https://github.com/Codewithsayanjib/small-crowds.git
cd small-crowds
make setup      # create .venv and install the packages
make analysis   # recompute the results
```

To redo one part:

```bash
.venv/bin/python -m src.analysis.dgpa
```

<details>
<summary><b>Which script makes which result?</b></summary>
<br>

| Question | Script in `src/analysis/` | Results |
|:--|:--|:--|
| Does DG-PA beat voting and self-consistency? | `dgpa.py` | `main/dgpa.csv`, `main/dgpa_paired_tests.csv` |
| How often is a judge helped or misled? | `verification_asymmetry.py`, `dgpa.py` | `main/verification_asymmetry.csv` |
| What does each advising setup cost? | `advising_energy.py` | `main/advising_accuracy_energy.csv` |
| How do all the mechanisms compare? | `mechanisms.py` | `main/mechanisms.csv` |
| When does asking more models help? | `escalation.py` | `main/escalation_selected.csv` |
| Do self-consistency and debate help? | `self_consistency.py`, `debate.py` | `main/self_consistency.csv`, `main/debate.csv` |
| Do models make the same mistakes? | `error_correlation.py` | `voting/error_correlation.csv` |
| Which voting rule is best? | `voting.py`, `correlation_aware_voting.py` | `voting/voting_rules.csv` |
| Can committee accuracy be predicted? | `committee_model.py`, `member_accuracy_model.py`, `openbookqa.py` | `voting/committee_predictions.csv` |
| Are the models' stated confidences reliable? | `bidding.py`, `bid_shares.py` | `bidding/calibration.csv`, `bidding/delegation.csv` |

</details>

## What's in the repository

```text
small-crowds/
├── config/            models (exact versions), prompts, question IDs, seeds, data splits
├── src/
│   ├── common/        model wrapper, prompts, energy measurement
│   ├── collect/       run the models: answers, bids, self-consistency, debate, advising
│   └── analysis/      turn the answers into results
├── data/
│   ├── processed/     one row per model and question, plus power readings
│   └── raw/           full reasoning, debate and advising texts
├── results/
│   ├── main/          DG-PA, advising, escalation, debate, all mechanisms
│   ├── voting/        voting rules, shared errors, committee prediction
│   ├── bidding/       confidence bids and delegation
│   └── extra/         further tests that are not in the paper
├── tools/             power logger and system information
└── tests/
```

<details>
<summary><b>The eleven models</b></summary>
<br>

| Family | Models |
|:--|:--|
| Qwen3 | 0.6B, 1.7B, 4B (4-bit), 4B (8-bit), 8B |
| Llama 3.2 | 1B, 3B |
| Gemma 3 | 1B, 4B |
| Phi-4 | mini |
| SmolLM3 | 3B |

All are 4-bit unless marked. Exact versions are in [`config/models.yaml`](config/models.yaml).

</details>

## Run the models yourself

This needs an Apple Silicon Mac. The study used a MacBook Air M4 with 16 GB of memory. Some models ask you to accept a licence on Hugging Face first.

```bash
.venv/bin/python -m src.collect.fetch_models
```

Start the power logger in a second terminal and leave it running:

```bash
sudo ./tools/power_logger.sh
```

Then collect the answers:

```bash
.venv/bin/python -m src.collect.run --config config/experiment.yaml --out data/my_run
```

The other collection scripts are `run_sc`, `run_debate`, `run_advise`, `run_advising_4b` and `run_energy_benchmark`. Each explains its options with `--help`, and can be stopped and restarted without losing work.

**How energy is measured.** `powermetrics` samples the power draw five times a second, and we count only the energy above idle. The DG-PA figures come from one controlled session in which every kind of call was timed on the same questions. The full power logs are 7.9 GB, so the readings needed here are in `data/processed/power.parquet`.

## Citation

Citation details will be updated soon.

## Licence

The code is under the [MIT licence](LICENSE). The benchmark questions (MMLU-Pro, ARC-Challenge, CommonsenseQA, HellaSwag, GSM8K, OpenBookQA) and the models keep their own licences.
