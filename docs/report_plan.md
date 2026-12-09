# Report plan (for Dat) - follows the required storyline:
# domain -> data -> insights -> design choices -> implementation -> evaluation -> conclusions
# Format: PDF, deadline 20 December 2026 (professor e-mail). Rubric points in brackets.
# All numbers below come from scripts in the repo; source given for each. Details: docs/experiments.md.

## 0. Presentation [1 pt]
- Clear structure, numbered figures/tables, every number with its source (CV or public LB).
- Team "G3 Team", 6 members with the professor's permission (keep the email, mention it).

## 1. Problem and domain [1.5]
- Task: rank the 596 test papers by reading priority (k..1), 0 = not recommended.
- Metric: Score = 2QR/(Q+R); Q = sum(w*g)/sum(w), g = (label-1)/4, w = 1/log2(rank+1);
  R = recall of papers with label >= 2. Ties broken by id order (as text).
- Public/private: 298 papers each; the final ranking uses the private set.
- Trade-off: recommending more raises R but lowers Q -> we cut the bottom 30%.

## 2. Data [1.5]
- train 2494 papers, 7 columns: id, title, venue, year, authors, doi, Label.
  test 596 papers, 6 columns: id, title, venue, year, authors, doi (no Label).
  data/raw/test.csv is delivered as RTF; src/data/clean_test.py rebuilds data/raw/test_clean.csv (read by src/config.py).
  Missing values: only authors (192 train, 41 test); all other columns complete.
- Labels 1-5, mean 2.435; label 1 = 36.2%, label 5 = 10.9% (figure label_distribution.png).
- 5 venues: cav 657, kr 661, lics 604, iclp 456, lpnmr 116 papers. Years 2016-2025 (+1 paper in 2026).
- Cleaning: src/data/clean_test.py. Validation groups: src/data/groups.py (explain why: avoid leakage between near-duplicate titles).
- External data tested (abstracts S2/OpenAlex, citations S2): not used in the final model.

## 3. Insights [1.5]  (figures: src/data/make_figures.py -> docs/figures/; course methods: src/insights_course_methods.py)
- Venue matters (label_by_venue.png): share of label >= 2 from 52% (lics) to 82% (lpnmr).
  Baseline "venue mean" alone: 0.5444.
- Year (label_by_year.png): mean label about 2.2-2.3 in 2016-2019, 2.5-2.7 in 2022-2025.
- Title length (title_length_by_label.png): median 8 words for every label -> not informative (negative insight).
- AGNES (G3, Ward, K=8, bge embeddings): reader has clear topic preferences.
  Cluster of 71 proceedings-like titles: 100% label 1 (rule found without labels).
  ASP cluster: mean label 4.23, 51% label 5. Model checking/automata cluster: 1.75, 55% label 1.
- Apriori (G5, min support 25 papers): answer+set+programming -> label >= 4 in 83% (lift 3.2);
  neural+networks 83% (lift 3.25); proceedings/conference/july -> label 1 in 100%.
- DBSCAN (G4): weak structure (2 clusters, 115 noise papers, mean label 2.22 vs 2.45). Report honestly.
- Limits: K and eps not tuned, cluster stability not tested.

## 4. Design choices and implementation [2]
- v1 Ridge on TF-IDF -> v2 + MiniLM -> v3 TF-IDF + venue + year + bge + specter (alpha 3)
  -> v4 = v3 + venue debias (lam=0.2) + Proceedings rule (CV 0.6445, public 0.64756)
  -> v5 rank blend 0.5 Ridge + 0.25 fine-tuned bge + 0.25 fine-tuned specter, 30% cut, Proceedings rule.
- Why Ridge: course methods on the same folds (src/compare_course_methods.py), score (diff vs Ridge):
  Ridge 0.6441 | linear SVM 0.6347 (-0.0094) | perceptron 0.6112 | naive bayes 0.6091 | decision tree 0.5774.
  Ridge wins 5/5 folds vs each. Caveat: only Ridge alpha was tuned.
  Possible reasons (hypotheses): classifiers lose the 3 vs 5 difference that Q needs; NB cannot use embeddings;
  trees handle thousands of sparse text features poorly.
- Validation: StratifiedGroupKFold 5 folds x 3 seeds; keep a change only if CV gain > 0.005.
- Rejected ideas (docs/experiments.md): kNN, KMeans, mpnet, SVR, abstracts, authors, meta FT,
  bge-large, citations, extra seeds, learned cut, SPECTER2/SciNCL,
  Qwen3 LLM embeddings 0.6B/4B (best +0.0016, kept only as hedge v6), fine-tuned Qwen3-0.6B (+0.0005),
  stacking / learned blend weights (-0.0017 to -0.0069).
- Results table v1..v5 (CV and public): copy from README.

## 5. Evaluation, errors, fairness [2]
- Q and R separately, same folds (src/analyze_errors.py):
  baseline Q 0.4270 R 0.7511 = 0.5444 | Ridge 0.5188 / 0.8498 = 0.6441 | v5 0.5252 / 0.8605 = 0.6521.
- Variability: fold std 0.0116 >> most gains (~0.001); seed noise on v5 about 0.001.
- Errors: label-5 dropped 0.4%; label-1 recommended 41.7%; label-1 in top 20: 1 of 100.
  Top label-1 errors mostly iclp ASP/ILP application papers: close to the best-rated ASP topic,
  so the model sees the topic, not the nuance. Give 2-3 titles from analyze_errors output.
- Fairness by venue (src/fairness_v5.py): recall gap max-min Ridge 0.343 -> v5 0.299.
  Remaining bias: iclp 90% recommended vs 74% label >= 2; lics 49% vs 52%. Precision 0.73-0.88.
  Debias 0.2 was used in v4, then dropped in v5: on the v5 blend it gives gap 0.272 but score -0.0041. Discuss: ratings are one reader's
  preferences, so favouring a venue is not necessarily unfair (trade-off).
- Leakage: grouped folds; test titles used only unsupervised (Proceedings rule); no test labels.
- Public LB overfitting: only 298 papers; we did not tune on the public score.

## 6. Conclusions [0.5]
- Worked: embeddings + fine-tuning + rank blend, Proceedings rule. Did not: see rejected list.
- Limits: small data, noisy CV, one reader. Future work: abstracts with better coverage, topic-aware error fixing.

## Appendix
- Team table: student IDs + contributions. Each member confirms their contribution (git authors are not reliable, shared PC).
- Reproducibility: repo README, scripts/run_all.ps1 (118 s), final commit hash (filled on 14 December).
