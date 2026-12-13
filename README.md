# Kaggle – Paper Recommendation (HCMUT Data Mining)

Kaggle team: **G3 Team** (6 members, with the professor's permission; the rules allow at most 5).

## Selected submission: v5

- File: `submissions/submission_v5.csv` (versioned), produced by `src/submission/make_submission_v5.py`.
- Method: rank blend of 0.5 Ridge (v3 features: TF-IDF + venue + year + bge + specter embeddings, alpha=3)
  + 0.25 fine-tuned `BAAI/bge-base-en-v1.5` + 0.25 fine-tuned `allenai/specter`.
- The bottom 30% of the ranking gets priority 0 (not recommended).
- Proceedings rule: titles matching "proceedings | Nth international/annual | international conference/workshop/symposium"
  are sent to the bottom (priority 0); 14 test titles are affected. This is an unsupervised use of test titles (no test labels used).
- Priorities are unique integers from k down to 1, then 0 for the rest.
- Scores: CV 0.6521 (fixed fine-tuning folds), public leaderboard 0.66093. Commit of v5: `8ffc7ef`.

## Team

| Member | Student ID | Contribution |
|---|---|---|
| Ayoub Er Rabhi | 2660034 | Pipeline (data loading, features, submission scripts) |
| Khánh Võ Ngọc Bảo | 2551796 | Fine-tuning of BGE and SPECTER on Colab |
| Marc Olivier Karl Sauce | 2660013 | Experiments v1 and v2 (TF-IDF, MiniLM) |
| Mossab Jellouli | 2660030 | Experiments v5 and v6, final tests, report |
| Trần Hà My | 2352770 | Reproducibility (README, run_all scripts) |
| Đạt Nguyễn Tiến | 2352240 | Experiments v3 and v4 |

## Results history

| Version | Description | CV | Public |
|---|---|---|---|
| v1 | Ridge | 0.623 | 0.599 |
| v2 | + MiniLM | 0.639 | 0.632 |
| v3 | Ridge, TF-IDF + venue + year + bge + specter | 0.6431 | 0.64287 |
| v4 | v3 + venue debias (lam=0.2, test venues, no labels) + Proceedings rule | 0.6445 | 0.64756 |
| **v5** | Rank blend Ridge + FT bge + FT specter, 30% cut, Proceedings rule | **0.6521** | **0.66093** |
| v6 (hedge) | v5 with Qwen3-Embedding-0.6B title embeddings added to Ridge (`make_submission_v6.py`); gain below the 0.005 threshold | 0.6538 | 0.65590 |

Score = 2QR/(Q+R): Q = weighted graded relevance (w = 1/log2(rank+1), g = (label-1)/4), R = recall of papers with label >= 2.

Validation details on fixed folds (`src/analyze_errors.py`):

| Method | Q | R | Score |
|---|---|---|---|
| Baseline (venue mean) | 0.4270 | 0.7511 | 0.5444 |
| Ridge only | 0.5188 | 0.8498 | 0.6441 |
| v5 | 0.5252 | 0.8605 | 0.6521 (std across folds 0.0116) |

## Data

- `data/raw/train.csv`, `data/raw/test.csv`, `data/raw/sample_submission.csv`: from the Kaggle competition page (not versioned).
- `data/raw/test_clean.csv`: `py -3.12 -m src.data.clean_test` (the Kaggle `test.csv` is an RTF file; this rebuilds a valid CSV).
- Embeddings `data/processed/embeddings/E_{tr,te}_<model>.npy`: computed on Google Colab with
  `src/features/embeddings_compare_colab.py`, then unzip `embeddings.zip` into `data/processed/embeddings/` (not versioned).
- Fine-tuned predictions `data/processed/finetune/` (`te_ft_bge.npy`, `te_ft_specter.npy`, `oof_ft_*.npy`, `folds_ft.npy`):
  produced by `src/features/finetune_colab.py` (test prediction = mean of the 5 fold models). **Versioned**, so the
  submission can be rebuilt without a GPU.
- External data (negative experiments only, NOT used in v5): abstracts from Semantic Scholar / OpenAlex
  (`src/data/fetch_abstracts.py`, `src/data/fill_abstracts_openalex.py`), citations from Semantic Scholar (`src/fetch_citations.py`).

## Pretrained models

| Name | Model | Used in v5 |
|---|---|---|
| bge | `BAAI/bge-base-en-v1.5` | yes (embeddings + fine-tuned) |
| specter | `sentence-transformers/allenai-specter` / `allenai/specter` | yes (embeddings + fine-tuned) |
| minilm, multiqa, mpnet | sentence-transformers models | no (tested) |
| bge-large | `BAAI/bge-large-en-v1.5` | no (tested, fine-tuned) |
| specter2, scincl | `allenai/specter2_base`, `malteos/scincl` | no (tested, fine-tuned) |
| qwen06, qwen4 | `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Embedding-4B` (LLM embeddings) | qwen06 embeddings in v6 only (hedge); fine-tuned qwen06 tested, no gain |

## Environment

- Local (Windows, CPU): Python 3.12, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.6.1, pandas 2.2.3, matplotlib 3.10.3.
  Install: `py -3.12 -m pip install -r requirements.txt` (same pinned versions as above; enough to run everything in
  `scripts/run_all.ps1` and the report analyses below, no torch needed).
- Colab (Tesla T4 GPU): sentence-transformers 5.7.0, torch 2.11.0+cu130, transformers 5.22.0.
- Seeds: fine-tuning seed 0, folds `random_state=0`; tie-breaking noise RandomState(123), scale 1e-6.
- Colab durations: fine-tuning base 588 s, meta 639 s, large 954 s, seeds 1/2 599/595 s, SPECTER2+SciNCL 573 s, Qwen3-4B embeddings 147 s, Qwen3-0.6B fine-tuning 1478 s (GPU peak 12.0 GB),
  title+abstract embeddings 99 s, title embeddings: not recorded.

## Validation

- Model selection: StratifiedGroupKFold, 5 folds x seeds 0, 1, 2; groups defined in `src/data/groups.py`.
  A change is kept only if it improves CV by more than 0.005 (gains below this are within noise).
- Blend comparisons use the fixed fine-tuning folds (`folds_ft.npy`), so all models are scored on the same splits.
- Seed noise on the v5 CV is about 0.001.

## Report analyses

Run from the repo root after `scripts/run_all.ps1` (same data and versioned fine-tuned predictions; CPU only).
None of these scripts changes the submission. Runtimes measured on 2026-11-11 (Windows, CPU).

| Command | What it produces | Time |
|---|---|---|
| `py -3.12 -m src.data.make_figures` | `docs/figures/label_distribution.png`, `label_by_venue.png`, `label_by_year.png`, `title_length_by_label.png`; prints mean label by year and title length by label | 2 s |
| `py -3.12 -m src.analyze_errors` | Q, R and score of the venue-mean baseline, Ridge alone and v5 on the fixed folds (`folds_ft.npy`, 30% cut); v5 error rates and example titles (label 5 dropped, label 1 at the top) | 3 s |
| `py -3.12 -m src.compare_course_methods` | Table of course methods (linear SVM, perceptron, naive Bayes, decision tree) vs Ridge and v5: Q, R, score, fold std, folds won | 20 s |
| `py -3.12 -m src.insights_course_methods` | Unsupervised insights on train: AGNES clusters (mean label, top words), DBSCAN clusters and noise, Apriori word rules towards high / low labels | 4 s |
| `py -3.12 -m src.fairness_v5` | Recall (label >= 2), share recommended and precision by venue for Ridge, v5 and v5 with venue debias 0.2; recall gap max-min | 4 s |
| `py -3.12 -m src.make_report_figures` | `docs/figures/fig_methods_qr.png` (Q, R, score per method) and `fig_recall_by_venue.png` (recall by venue, Ridge vs v5); same protocol, stops with an error if v5 is not 0.6521 | 23 s |

Expected values are logged in `docs/experiments.md` (entries of 2026-11-05).

## How to reproduce the selected submission

1. Put the Kaggle files in `data/raw/`, then run `py -3.12 -m src.data.clean_test`.
2. On Colab, run `src/features/embeddings_compare_colab.py` and unzip `embeddings.zip` into `data/processed/embeddings/`.
3. (Optional, GPU) Re-run `src/features/finetune_colab.py` on Colab; otherwise use the versioned files in `data/processed/finetune/`.
4. From the repo root: `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1`

Expected: `check_submission` passes, `submissions/submission_v5.csv` is identical to the versioned file
(`git status` shows no change), and `src.analyze_errors` prints v5 = 0.6521. Runtime: about 2 minutes (118 s, Windows, CPU only).

Hedge submission v6 (not selected on Kaggle, only v5 is the final submission): `py -3.12 -m src.submission.make_submission_v6` then
`py -3.12 -m src.submission.check_submission submission_v6.csv`. It needs the Qwen3-0.6B title embeddings
`data/processed/embeddings/E_tr_qwen06.npy` / `E_te_qwen06.npy`, versioned because GPU fp16 encoding is not bit-exact
(to recompute them: `src/features/embeddings_llm_colab.py` on Colab). Expected: `submissions/submission_v6.csv` unchanged.

## Limitations

- Public and private sets have only 298 papers each: leaderboard differences of about 0.01 may be noise;
  we did not tune on the public score.
- Fold std (0.0116) is much larger than most tested improvements (~0.001), so many negative results are inconclusive.
- GPU fine-tuning is not bit-exact; this is why fine-tuned predictions are versioned.
- Known error: label-1 papers ranked at the top come mostly from iclp (ASP/ILP applications); models capture the topic, not this nuance.
- Negative experiments (kNN, KMeans, mpnet, SVR, abstracts, authors, meta FT, bge-large, citations, seeds, learned cut,
  SPECTER2/SciNCL, Qwen3 LLM embeddings, fine-tuned Qwen3-0.6B, stacking) are logged in `docs/experiments.md` and `docs/context_en.md`.
