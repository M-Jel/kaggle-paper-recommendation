# Project context (read this first) - updated 2026-11-04

## 1. Competition
- Kaggle "Assignment Data Mining - 261" (HCMUT, CO3029, Prof. Ngoc-Tu Vu, tuvn@hcmut.edu.vn). Team: **G3 Team**.
- Train: 2,494 papers with `Label` 1-5. Test: 596 papers, labels hidden. Columns: `id, title, venue, year, authors, doi`.
- **Labels = personal reading preferences of ONE researcher**, not scientific quality (Data page).
  1 = "do not read", 2-5 = increasing priority.
- Submission: CSV `id,priority`, one row per test id, finite, nonnegative.
  0 = not recommended, higher = read earlier. Ties are broken by ascending id as text (we use unique priorities).
- Test = 298 Public + 298 Private papers, scored independently. **Final ranking = Private.**
- 3 submissions per day. Closes around early/mid December 2026 (check the exact date on Kaggle).

## 2. Metric (Evaluation tab)
- Q = sum(w_r * g_r) / sum(w_r), g = (rating-1)/4, w_r = 1/log2(r+1), over recommended papers only (not normalized).
- R = recommended papers with rating >= 2 / all papers with rating >= 2 in the split.
- Score = 2QR/(Q+R). Local implementation: `comp_score` in the experiment scripts (drop the 30% lowest = priority 0).
- **Inconsistency**: the Overview says "60% normalized relevance + 40% coverage measured through title similarity".
  The Evaluation tab says harmonic mean and "title similarity is not part of the metric".
  CONFIRMED by the professor (2026-11-05): the Evaluation tab is correct. The Overview 60/40 refers to the assignment grade (60% competition + 40% report).

## 3. Rules
- No manual or AI labeling of the test set (so: no LLM zero-shot scoring, no pseudo-labelling).
- No attempt to identify public/private papers. No code sharing between teams.
- External data and pre-trained models allowed if cited. Unsupervised use of test metadata must be declared.
- At least one course method (regression, classification, clustering, association rules): we use Ridge regression.
- Grade = 0.6 x ranking grade (percentile bands on the Private leaderboard among course teams;
  public score below baseline 0.60953 = 6.5) + 0.4 x report.
- Report rubric: presentation 1, formulation 1.5, data analysis 1.5, insights 1.5, design 2,
  evaluation/errors/fairness 2, conclusions 0.5.
- Deliverables: exact submitted CSV, report (GitHub URL, final commit hash, team name, names, MSSV,
  contributions, submission ids), complete README (versions, seeds, commands, validation, runtime).

## 4. Data facts
- Train labels: 1: 903, 2: 514, 3: 438, 4: 367, 5: 272 (36% are 1s).
- `authors` missing: 192 train, 41 test. 9 duplicated titles (grouped in CV).
- 5 venues. Mean label: lpnmr 3.14, iclp 2.94, kr 2.73, cav 2.12, lics 1.94. The test has no iclp.
- Years 2016-2026. `id` is not used as a feature (corr -0.28, probably a sorting artifact).
- The title carries almost all the signal.

## 5. Validation
- StratifiedGroupKFold 5 folds x seeds 0,1,2, groups = normalized title, drop 30%.
- Fine-tuning comparisons use the fixed 5 folds saved in `data/processed/finetune/folds_ft.npy`.
- Noise: public score std ~0.02 on 298 papers. Decision rule: keep a change only if >= +0.005 CV
  and >= 4/5 folds won. Versions are chosen by CV, not by public score.

## 6. Results
| Version | Model | CV | Public |
|---|---|---|---|
| v1 | Ridge a=3, TF-IDF title + venue + year | 0.623 | 0.599 |
| v2 | + MiniLM embeddings | 0.639 | 0.632 |
| v3 | Ridge + TF-IDF + venue + year + BGE + SPECTER embeddings | 0.6431 | - |
| v4 | v3 + venue debias lam=0.2 + "Proceedings" rule | 0.6445 (FT folds) | 0.64756 |
| **v5** | rank blend 0.5 Ridge + 0.25 FT bge-base + 0.25 FT specter + Proceedings rule | **0.6521** (FT folds, 5/5 won) | **0.66093** |

- v5 = best, commit `8ffc7ef`, script `make_submission_v5.py`. Public rank 14 (2026-11-04).
- Fine-tuning: BERT regression, MSE on standardized label, 4 epochs, lr 2e-5, bs 32, maxlen 64, seed 0,
  Colab Tesla T4 (torch 2.11.0+cu130, transformers 5.22.0). OOF Spearman: FT bge 0.645, FT specter 0.628, Ridge 0.633.

## 7. Negative results (keep for the report)
- kNN 0.603, KMeans 0.568, Ridge+kNN ensembles: worse than Ridge.
- mpnet, embedding weight x1.5, targets y^2 and 2^y, SVR RBF, Ridge/SVR blends: no gain.
- Abstracts (S2 + OpenAlex, 73% coverage): title+abstract embeddings -0.008 to -0.001.
- Author features: no gain.
- Venue debias inside the v5 blend: lowers the score (used in v4 only).
- FT "venue year: title" (meta): corr 0.945/0.927 with the title-only models, blends -0.0013 to -0.0004.
- FT bge-large (lr 1e-5, 954 s): OOF 0.641, corr 0.940 with FT bge; best blend +0.0011 (3/5 folds).
- Qwen3-Embedding 0.6B / 4B title embeddings (LLM, 2026-11-29): best +0.0016 (qwen06 added to Ridge, 4/5 folds); 4B not better than 0.6B.
- Fine-tuned Qwen3-0.6B: OOF 0.630, corr 0.875 with FT bge, best blend +0.0005 on v5 / +0.0004 on v6.

## 8. Fairness
- Venue debias (v4): lics recall 0.620 -> 0.682, max-min recall gap 0.352 -> 0.279.
- v5 trade-off: share of lics papers recommended 0.567 -> 0.540.

## 9. Environment and data
- Windows, VS Code, PowerShell, Python 3.12 (`py -3.12 -m src.xxx` from the root). torch is blocked locally: GPU work runs on Colab.
- `data/` and `submissions/` are in .gitignore; outputs needed for reproduction are added with `git add -f`.
- External data: `data/external/abstracts.csv`, `texts_abs.csv` (S2 + OpenAlex), `citations.csv` (in progress).
- API keys stored with setx: `S2_API_KEY`, `OPENALEX_API_KEY`.
- File list: `git ls-files`. Every experiment is logged in `docs/experiments.md`.

## 10. Remaining work
- [x] Citation features: weak signal (within venue+year Spearman <= 0.12), not used.
- [x] Metric confirmed by the professor. 22 teams on the public leaderboard (2026-11-05). [ ] Check the exact deadline.
- [ ] README: versions, runtimes, MSSV, contributions. Invite the professor to the GitHub repo.
- [ ] Report following the rubric. Final choice by CV (v5 for now). Record `git rev-parse HEAD`.

