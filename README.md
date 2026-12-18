# Robust Arabic Dialect Identification Under Code-Switching

**CSC 5351 Neural Networks · Al Akhawayn University · Fall 2026**
Riyad El Bannay and Mehdi Nassib · Professor: Dr. Asmae Mourhir

We compare a character n-gram SVM, two fine-tuned pretrained transformers (AraBERT v02, subword; CANINE-s, character-level) and **Char-TF**, a small character-level transformer we wrote and trained from scratch, on six Arabic varieties of MADAR Corpus-6 (Beirut, Cairo, Doha, MSA, Rabat, Tunis). We then test each model on **230 paired sentences**: 115 Moroccan Darija sentences, each rewritten with French and with English insertions, and measure how much Darija recall drops. Finally we test a fix: training with synthetic code-switching.

## Main results

| Model | Clean macro-F1 | Darija recall: original → code-switched | Change (pts) |
|---|---|---|---|
| N-gram SVM | 92.4 | 96.5 → 95.2 | −1.3 (n.s.) |
| AraBERT v02 | 90.7 ± 0.1 | 93.0 → 93.9 | +0.9 (n.s.) |
| CANINE-s | 89.8 ± 0.2 | 90.7 → 88.3 | −2.5 (significant in 2/3 seeds) |
| Char-TF (ours) | 82.7 ± 1.7 | 85.2 → 73.2 | −12.0 (significant in 3/3 seeds) |
| Char-TF + code-switching augmentation | 85.7 ± 0.3 | 89.0 → 86.4 | −2.6 |

Mean ± standard deviation over seeds 42, 43, 44 (the SVM is deterministic and run once). Significance: exact McNemar test on the paired outcomes.

## Experiments (same order as in the paper)

| Experiment | Question | Data | Prompts | Notebooks | Results |
|---|---|---|---|---|---|
| **exp01_clean_benchmark** | How do the four models compare on clean dialect text? | MADAR Corpus-6 (`data/raw/`, see `data/README.md`) | none (see `prompts/`) | `notebooks/exp01_train_and_predict_kaggle.ipynb` (training, Kaggle T4); `notebooks/exp01_clean_benchmark_analysis.ipynb` | `results/exp01_clean_benchmark/` (`results_<model>_s<seed>.json`, `table_A_clean.csv`) |
| **exp02_codeswitch_robustness** | How much Darija recall does each model lose when French/English words are inserted? | `data/processed/codeswitched.csv` | none | predictions come from the exp01 run; `notebooks/exp02_codeswitch_robustness_analysis.ipynb` | `results/exp02_codeswitch_robustness/` (`cs_predictions_*.csv`, `table_B_codeswitch.csv`, `table_B2_per_seed_mcnemar.csv`, `table_C_errors.csv`, `fig_codeswitch_drop.png`) |
| **exp03_codeswitch_augmentation** | Does training with synthetic code-switching fix Char-TF's drop? | MADAR Corpus-6 + `data/processed/codeswitched.csv` (test only) | none | `notebooks/exp03_codeswitch_augmentation_kaggle.ipynb` (Kaggle T4); `notebooks/exp03_codeswitch_augmentation_analysis.ipynb` | `results/exp03_codeswitch_augmentation/` (`results_*.json`, `cs_predictions_*.csv`, `table_D_fix.csv`, `table_E_fix_vs_baseline.csv`) |
| **exp04_tashkeel_check** | Does removing tashkeel change the results? | MADAR Corpus-6 | none | `notebooks/exp04_tashkeel_check.ipynb` (numbers produced in the exp01 run, Part 4) | `results/exp04_tashkeel_check/tashkeel_check.json` |

## Repository layout

```
data/
  raw/            MADAR is licensed for research only and is not redistributed (instructions in data/README.md);
                  codeswitch_115.xlsx = our annotated code-switched sentences
  processed/      codeswitched.csv = the 230 test pairs used by every experiment
prompts/          no prompt-based experiments (all models are trained or fine-tuned classifiers)
notebooks/        exp01_… to exp04_…, in the order of the paper
src/              reusable code
  data.py               MADAR loader, tashkeel/tatweel removal, code-switched test set with leakage check
  char_transformer.py   Char-TF (hand-written multi-head self-attention, 2 pre-LN blocks, ~290k parameters)
  models.py             n-gram SVM, AraBERT/CANINE fine-tuning, Char-TF training loop (optionally augmented)
  augmentation.py       code-switching augmentation and the strip-Latin baseline fix
  evaluation.py         macro-F1, paired Darija recall, exact McNemar test
results/          one folder per experiment: per-run JSON, predictions (CSV), tables and figures
documentation/
  paper/          final paper (Word source and PDF, IEEE conference format)
  presentation/   final presentation (PowerPoint) and speaker script
```

## How to reproduce

1. Get MADAR v1.1 (see `data/README.md`) and put the per-city `.tsv` files in `data/raw/MADAR/`.
2. Upload them, together with `data/processed/codeswitched.csv`, as a Kaggle dataset, then run `notebooks/exp01_train_and_predict_kaggle.ipynb` and `notebooks/exp03_codeswitch_augmentation_kaggle.ipynb` with a **T4 GPU** and Internet on (about 3 h and 1 h). Each run writes its results JSON and predictions.
3. Copy the outputs into `results/exp01_…` and `results/exp03_…`, then run the analysis notebooks (CPU, seconds) to rebuild every table and figure of the paper.

```
pip install -r requirements.txt
```

## Setup in brief

| | N-gram SVM | AraBERT v02 | CANINE-s | Char-TF (ours) |
|---|---|---|---|---|
| Input | char 1–5-grams, TF-IDF (400k) | WordPiece subwords | Unicode characters | own 57-symbol character vocabulary |
| Pretraining | none | Arabic corpora | 104 languages | none |
| Max length | – | 64 tokens | 160 chars | 128 chars |
| Training | C ∈ {0.1, 0.3, 1} on dev (C = 1) | 3 epochs, lr 2e-5, batch 32 | 4 epochs, lr 5e-5, batch 32 | up to 40 epochs, lr 1e-3, batch 128, early stopping (patience 5) |

All models use the same text cleaning (tashkeel and tatweel removed; alef forms, ة and ى kept) and the best epoch is selected on the development set; the test sets are never used for any choice.

## Use of generative AI

Claude was used to support the refinement of clarity and readability in some paragraphs, to help debug the experimental code, to organize the repository, and to produce the figures. The authors designed the study, wrote the paper, created the code-switched test set with native speakers, conducted the experiments, verified all reported values against the result files, and revised the final manuscript.
