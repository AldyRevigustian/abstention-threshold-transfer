# The Price of Transferring an Abstention Threshold Across Languages

Code and results for the paper

> Aldy Revigustian, Marcellino Asanuddin, Kevin Ahmad Fahreza, Muhammad Fikri Hasani.
> **The Price of Transferring an Abstention Threshold Across Languages.**
> International Conference on Informatics, Multimedia, Cyber, and Information System (ICIMCIS 2026), Jakarta, Indonesia.

A question-answering system can decline questions that its documents cannot answer. Conformal risk control sets the score threshold for this, so that the share of unsupported answers stays below a chosen level. The guarantee only holds where the threshold was calibrated.

We test three things:

- RQ1: does the threshold keep its guarantee in another language?
- RQ2: can it be repaired without labels from that language?
- RQ3: if not, how many labels repair it, and can an LLM judge provide them?

## Data and models

All data and models are public. The notebooks download them; this repository does not include them.

| Data / model | Used for | Source |
|---|---|---|
| TyDi QA (primary task, validation) | Main benchmark, 11 languages | https://huggingface.co/datasets/google-research-datasets/tydiqa |
| MS MARCO | English control; training data for five reranker variants | https://microsoft.github.io/msmarco/ |
| IDK-MRC | Indonesian control | https://huggingface.co/datasets/rifkiaputri/idk-mrc |
| MIRACL v1.0 (train + dev) | Second benchmark | https://huggingface.co/datasets/miracl/miracl and https://huggingface.co/datasets/miracl/miracl-corpus |
| Mr. TyDi | Overlap check with the reranker's training data | https://huggingface.co/datasets/castorini/mr-tydi |
| bge-reranker-v2-m3 (BAAI) | Reranker B0 and base of the trained variants | https://huggingface.co/BAAI/bge-reranker-v2-m3 |
| Gemini 3.5 Flash-Lite, Gemini 3.1 Flash-Lite | LLM judges (Google Gemini API) | https://ai.google.dev |

## Reranker variants

| Name in code | Description |
|---|---|
| `B0` | Public `bge-reranker-v2-m3`, no training |
| `B1` | B0 trained on English MS MARCO with binary cross-entropy |
| `B-sm` | Like B1, with label smoothing 0.1 |
| `M-0.1`, `M-0.2`, `M-0.5` | Like B1, with a calibration penalty (MMCE) of weight 0.1, 0.2, 0.5 |
| `B2` | B1 with temperature scaling. Not used in the paper: it gives the same decisions as B1 |

## Layout

```
notebooks/            Colab notebooks
  NB2_training          train the reranker variants
  NB2_train_B2_*        temperature for B2
  NB3_*                 scoring and metrics on English
  NB*_id_*              IDK-MRC (Indonesian) control
  tydiqa/               main benchmark, NB1 to NB14
  miracl/               second benchmark and the LLM judge
scripts/              analyses, the LLM judge, Fig. 2
results_tydi/         results, TyDi QA
results_miracl/       results, MIRACL
results_id/           results, IDK-MRC
results_extra/        extra analyses with their scripts
abstention_calibration/  calibrate.py: set your own threshold from a small labeled sample
```

## Running the experiments

The notebooks run on Google Colab, with Google Drive for storage.

1. **Train the variants.** Run `notebooks/NB2_training.ipynb`, then `NB2_train_B2_temperature.ipynb`. B0 needs no training.
2. **English scores.** `NB3_evaluation.ipynb` scores the English data. `NB3_metrics.ipynb` computes the metrics.
3. **TyDi QA.** In `notebooks/tydiqa/`, run in order:
   - `NB1` builds the benchmark and `NB2` scores it;
   - `NB3` computes metrics;
   - `NB4` transfers the frozen threshold (RQ1);
   - `NB5` to `NB9` test label-free corrections (RQ2);
   - `NB10` and `NB11` are controls;
   - `NB12` to `NB14` cover labeled recalibration and automatic labeling (RQ3).
4. **IDK-MRC.** `NB1_id_build_abstention`, `NB2_id_infer`, `NB3_id_metrics`, `NB4_id_transfer`, `NB5_id_label_free_align`.
5. **MIRACL.** `notebooks/miracl/NB0` to `NB3`. `NB4_judge_real` runs the LLM judges.
6. **LLM judges, locally.** Run `python scripts/run_judge.py`. It reads Gemini API keys from `secrets/gemini_keys.txt`, one per line as `label key`. That folder is in `.gitignore`. Never commit keys.
7. **Analyses and figure.** The scripts in `scripts/` compute the intervals and counts in the paper from the CSV files in `results_*`. `scripts/plot_fig_frontier.py` draws Fig. 2.

The reranker scores (about 260 MB of `.pkl` files in `scores/`) are not included. Steps 2 to 5 create them.

## Requirements

Python 3.10 or newer, with the packages in `requirements.txt`. Training and scoring need a GPU; a free Colab T4 is enough. The analysis scripts run on a CPU.

## Citation

```bibtex
@inproceedings{revigustian2026price,
  title     = {The Price of Transferring an Abstention Threshold Across Languages},
  author    = {Revigustian, Aldy and Asanuddin, Marcellino and Fahreza, Kevin Ahmad and Hasani, Muhammad Fikri},
  booktitle = {Proc. International Conference on Informatics, Multimedia, Cyber, and Information System (ICIMCIS)},
  year      = {2026}
}
```
