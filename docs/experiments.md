v1, CV 0,623, public 0,599.
v2, CV 0,639, public = 0.63239.
Embeddings comparison (Ridge a=3, drop 30%): best tfidf+bge+specter 0.643 (+0.004 vs v2 0.639, below 0.005 noise threshold); specter alone 0.617; any embedding adds ~+0.016 over TF-IDF
Tuning (alpha 1–12, drop 0.25–0.40): plateau at alpha 2–5, drop barely matters. tfidf+bge+specter (a=3, drop 0.3) 0.643, +0.0043 vs v2, wins 11/15 folds (folds not independent). Chosen for v3; best grid cell (a=5, 0.35, 0.644) not used (selection bias).
Authors (split on ','; 71% of test papers have ≥1 known author): author bag −0.004 (3/15 wins), out-of-fold target encoding m=5/20 −0.001 (6–7/15), missing flag +0.000. Not kept (likely redundant with title/venue; bag overfits).
Hybrids on top of v3: kNN30 on BGE+SPECTER alone 0.631 (vs 0.603 with TF-IDF); ridge+0.3 kNN +0.0008 (8/15); logreg selection + ridge order −0.002 to −0.006; rank average ridge+logreg −0.001 to −0.002. Not kept: models share the same features, so their errors are correlated.
Proceedings volumes: 56/56 (strict 'proceedings') and 69/69 (broad pattern) train titles have Label 1; 14 test titles match. v3 already ranks them low (mean percentile 0.10, 89% below the 30% cut). Flag as feature −0.0002; push-to-bottom rule +0.0007 (7 wins / 0 losses / 8 ties). Kept as post-processing (strict pattern). New CV reference with title-or-id groups: 0.6423.
On the test set, all 14 matching titles already have priority 0 in v3: the rule changes nothing for v3 (kept as a safeguard).
Error analysis (v3 + proceedings rule, OOF, 3 seeds): Spearman 0.632. Ridge shrinks ratings to the mean (Label 1 err +0.89, Label 5 err -1.40) but order is good (recommended: Label 5 99%, Label 1 44%). Weak spot: Label 2 only 71% recommended. Venue drives the ranking: Label-1 papers recommended 65% in iclp/kr/lpnmr vs 27% in lics; venue bias ~0, so within-venue discrimination is the limit. Worst errors: short/vague or off-topic titles (misses), on-topic titles with Label 1 (false alarms) -> title alone is not enough.

Fairness (OOF, v3): recall of Label>=2 by venue: iclp 0.97, lpnmr 0.96, kr 0.95, cav 0.75, lics 0.63 -> the global 30% cut falls mostly on low-mean venues (cav 2.12, lics 1.94); good papers there are penalised by their venue. By year: recall 0.80 (2016-18) to 0.88 (2024-26), follows the share of good papers, bias ~0. Missing authors: recall 0.93 vs 0.84, Label-1 recommended 27% vs 46%, not disadvantaged.

## Abstracts (title + abstract embeddings)
- Sources: Semantic Scholar batch API (1820 abstracts) + OpenAlex by DOI (445). 47 S2 and 62 OpenAlex abstracts rejected (title similarity < 0.9, wrong paper).
- Coverage: 73.3% train, 73.2% test; by venue: lics 0.96, cav 0.78, kr 0.65, iclp 0.59, lpnmr 0.16 (Springer abstracts missing in both APIs).
- Embeddings on Colab T4 (99 s): bge "title abstract", specter "title[SEP]abstract"; title only when no abstract (cos = 1.0 with v3 vectors on those rows).
- CV (Ridge alpha=3, drop 30%, 5 folds x 3 seeds), reference v3 = 0.6431:
  - bgeabs + specterabs 0.6352 (-0.0079, won/lost 1/14)
  - bge + specterabs 0.6408 (-0.0023, 5/10)
  - bgeabs + specter 0.6403 (-0.0028, 8/7)
  - all four 0.6420 (-0.0011, 6/9)
- Decision: not kept. Hypotheses (not verified): uneven missingness (LPNMR) mixes two kinds of vectors; abstracts dilute the topic signal of the title.

## Model variants and venue debiasing (compare_models.py, compare_models2.py, debias_fairness.py)
- Reference v3 CV 0.6431. No gain: + mpnet (+0.0004), embedding weight x1.5 (-0.0003), target y^2 (-0.0007), 2^y (-0.0023), SVR rbf (-0.0041, 1/14), rank avg ridge/SVR (+0.0001 / +0.0007).
- Venue debias (post-processing: shift predictions by -lam * (venue mean - global mean), no test labels used): lam 0.1 +0.0010 (10/5), 0.2 +0.0016 (11/4), 0.25 +0.0016 (11/4), 0.3 +0.0011 (10/5), 0.5 -0.0013.
- Fairness, recall (label >= 2) by venue, v3 -> debias 0.2: lics 0.620 -> 0.682, cav 0.760 -> 0.782, iclp 0.971 -> 0.946, kr 0.950 -> 0.924, lpnmr 0.972 -> 0.961. Max-min gap 0.352 -> 0.279.
- Decision: candidate for v4 (small but consistent gain + fairness). Uses test venues (unsupervised metadata), to declare in the report.

## v4 submission
- v3 + venue debias lam=0.2 + proceedings rule (broad pattern, 14 test titles). 6/417 recommendations changed vs v3 (Spearman 0.993).
- Public LB: 0.64756 (v3: 0.64287). Test has no iclp paper (4 venues).

## v5 submission (fine-tuning blend)
- Fine-tuned BGE / SPECTER title regressors on Colab T4 (finetune_colab.py, 4 epochs, lr 2e-5, 5 folds, 588 s). OOF Spearman: FT bge 0.645, FT specter 0.628, ridge 0.633 (same folds).
- Same-fold CV vs v4 (0.6445): rank blend 0.5 ridge + 0.25 FT bge + 0.25 FT specter = 0.6521 (+0.0076, 5/0). Venue debias lowers the blends (-0.003 to -0.004): not used.
- Public LB: 0.66093 (v4: 0.64756). Fairness trade-off: lics share recommended 0.567 -> 0.540.

## Fine-tuning with "venue year: title" text, seed 1 (finetune_meta_colab.py, compare_finetune_meta.py)
- Colab T4, 639 s. OOF Spearman: bgemeta 0.645 (title only: 0.645), spectermeta 0.632 (0.628).
- Very correlated with the title-only models (OOF Spearman 0.945 / 0.927).
- Same-fold CV vs v5 (0.6521): meta blend -0.0004 (3/2), all 4 FT models -0.0013 / -0.0009, all equal -0.0005. Not kept.

- FT bge-large (lr 1e-5, 4 ep, seed 0, 954 s on T4): folds 0.663/0.637/0.626/0.627/0.659, OOF Spearman 0.641 (base: 0.645). Blend test pending.
- bge-large in blend (same folds): corr with FT bge 0.940; best blend 50 ridge/16.7 each FT = +0.0011 (3/5 folds). Negative, v5 kept.
- Citations (S2: citationCount, influentialCitationCount, referenceCount; coverage train 89%, test 90%): Spearman with Label raw -0.06..+0.00, within year ~0, within venue+year +0.07..+0.12. Mean Label by within-year citation quartile 2.49/2.47/2.38/2.33 (more cited = slightly less liked: labels are personal taste, not popularity). Not used.
- 2026-11-05: professor confirmed the metric = Evaluation tab (harmonic mean of Q and recall R; title similarity not used). Overview 60/40 = assignment grade.
- Drop share re-tuned for v5 (same 5 folds): 0.20 0.6380, 0.25 0.6447, 0.28 0.6484, 0.30 0.6521, 0.32 0.6539 (+0.0017, 4/5), 0.35 0.6511, 0.40 0.6523. Flat plateau 0.30-0.40 (train has 36% label 1); gain below 0.005, drop 0.30 kept.

## 2026-11-05 - Fine-tuning training seeds 1 and 2 (folds fixed, random_state=0)
- Same setup as seed 0 (4 epochs, lr 2e-5, batch 32, maxlen 64), Colab T4.
- bge OOF Spearman: s0 0.645 / s1 0.643 / s2 0.643 (per fold s1: 0.660 0.641 0.642 0.622 0.649; s2: 0.669 0.625 0.649 0.637 0.647)
- specter OOF Spearman: s0 0.628 / s1 0.629 / s2 0.626 (per fold s1: 0.607 0.608 0.645 0.628 0.657; s2: 0.616 0.609 0.627 0.628 0.649)
- Time: s1 599 s, s2 595 s. Files: data/processed/finetune_s1, finetune_s2.
- Next: compare v5 vs blend with 3-seed averaged FT predictions.
- Result (src/compare_seeds.py): bge 3-seed avg OOF 0.651, specter 0.637; seed corr 0.947-0.971.
- Blend CV: v5 seed0 0.6521 | seed1 0.6516 | seed2 0.6513 | 3-seed avg (raw) 0.6514 (-0.0007, 1/4 folds) | rank mean 0.6514 (-0.0007, 1/4).
- Negative: better single models, no blend gain. Seed noise on v5 CV ~0.001 (< 0.005 threshold). v5 kept.

## 2026-11-05 - Cut chosen by a classifier P(label>=2) (src/compare_cut.py)
- Logistic regression (C=1, same features as Ridge) picks the 30% dropped; v5 order kept inside.
- v5 0.6521 | logistic instead of ridge 0.6499 (-0.0022, 1/4) | MAIN cut 50 logit/25/25 0.6515 (-0.0006, 3/2) | cut logistic alone 0.6432 (-0.0089, 0/5).
- Negative. Insight: FT models are essential for the cut; the blend already selects well. Same features => no new information.

## 2026-11-05 - Fine-tuned SPECTER2 base + SciNCL (src/features/finetune_sci_colab.py, src/compare_sci.py)
- Same setup as v5 FT (seed 0, folds random_state=0), Colab T4, 573 s.
- OOF Spearman: specter2 0.648 (folds 0.664 0.617 0.645 0.653 0.664), scincl 0.642 (0.654 0.603 0.634 0.653 0.668).
- Corr: specter2-specter 0.918, specter2-bge 0.914, scincl-specter 0.912, scincl-bge 0.908, scincl-specter2 0.955.
- Blend CV: v5 0.6521 | MAIN 50 ridge/12.5 x 4 FT 0.6507 (-0.0015, 2/3) | 50/25 bge/25 specter2 0.6505 (-0.0016) | 50/16.7 bge/spec/specter2 0.6518 (-0.0003) | 40/15 x 4 0.6512 (-0.0009).
- Negative. Better single models (OOF) do not improve the blend. Experiments stopped; v5 is final.

## 2026-11-05 - Component scores and error analysis (src/analyze_errors.py), fixed FT folds, drop 30%
- Venue-mean baseline: Q 0.4270 R 0.7511 score 0.5444 (fold std 0.0064)
- Ridge alone: Q 0.5188 R 0.8498 score 0.6441 (fold std 0.0102)
- v5: Q 0.5252 R 0.8605 score 0.6521 (fold std 0.0116). v5 improves both Q and R; Q is the limiting factor.
- v5 errors: label-5 dropped 0.4%; label-1 still recommended 41.7%; label-1 in top 20 per fold: 1/100.
- Top-ranked label-1 papers: 4/6 from iclp, on liked topics (ASP/ILP) but applied (traffic signs, TSP, LLM). Hypothesis: title models capture topic, not this nuance.

- 2026-11-05: run_all.ps1 extended to v5 (make_submission_v5, check, analyze_errors). Full run 118 s; submission_v5.csv rebuilt identical to the versioned file; v5 CV 0.6521 reproduced.

- 2026-11-05: course methods vs Ridge (src/compare_course_methods.py, folds_ft, 30% cut, untuned defaults except Ridge alpha=3). Score (diff vs Ridge): v5 0.6521 (+0.0081, 5/5) | Ridge 0.6441 | linear SVM 0.6347 (-0.0094) | perceptron 0.6112 (-0.0329) | naive bayes TF-IDF+venue 0.6091 (-0.0350) | decision tree 0.5774 (-0.0667) | venue baseline 0.5444. Ridge wins all folds vs every G1 method. Report only, v5 unchanged.

- 2026-11-05: insights with course methods on train (src/insights_course_methods.py, report only). AGNES Ward K=8 on bge: cluster of 71 proceedings-like titles all label 1 (rule found unsupervised); ASP cluster mean label 4.23 (51% label 5); model checking/automata cluster 1.75. DBSCAN (eps heuristic 0.261): 2 clusters, 115 noise papers, mean label 2.22 vs 2.45, weak structure. Apriori (min support 25): answer+set+programming -> label>=4 83% (lift 3.2), neural+networks 83% (lift 3.25); proceedings/conference/july -> label 1 100%. K and eps not tuned, stability not tested.

- 2026-11-05: fairness by venue for v5 (src/fairness_v5.py, folds_ft, 30% cut). Recall (label>=2) gap max-min: Ridge 0.343, v5 0.299, v5 debias 0.2 0.272 (score 0.6480, -0.0041 vs v5). lics recall 0.633 -> 0.680 with v5. Precision by venue 0.73-0.88. Over-recommended: iclp 90% recommended vs 74% label>=2; under: lics 49% vs 52%. v5 kept unchanged. Also make_figures.py: labels -> tick_labels (matplotlib warning), figures unchanged.

- 2026-11-11: run_all.ps1 re-run after reinstalling the local packages from requirements.txt (Python 3.12 had lost them): checks OK, submission_v5.csv identical, v5 CV 0.6521 reproduced, 129 s.
- 2026-11-11: src/make_report_figures.py (report only, folds_ft, 30% cut): fig_methods_qr.png and fig_recall_by_venue.png. Control v5 0.6521 OK; all Q/R/score values and recall by venue identical to compare_course_methods.py and fairness_v5.py.

## 2026-11-29 - v6: LLM title embeddings Qwen3-Embedding 0.6B / 4B (src/features/embeddings_llm_colab.py, src/compare_llm.py)
- Title only, instruction prompt "Given the title of a computer science paper, represent its research topic", float16, normalized.
  Colab T4: qwen4 encoded in 147 s (dims qwen06 1024, qwen4 2560). Colab gotcha: `pip install -U sentence-transformers` replaced CUDA torch by a CPU build.
- Protocol: fixed FT folds (folds_ft), 30% cut. Score (diff vs v5, folds won):
  v5 0.6521 | ridge v3 + qwen06 alone 0.6471 (-0.0050) | v5 with ridge v3 + qwen06 0.6538 (+0.0016, 4/5) | v5 + ridge(qwen06) 4th member 0.2 0.6522 (+0.0001, 3/5) | ridge(qwen06) alone 0.6298
  ridge v3 + qwen4 alone 0.6439 (-0.0082) | v5 with ridge v3 + qwen4 0.6507 (-0.0014, 1/5) | v5 + ridge(qwen4) 0.2 0.6498 (-0.0023, 0/5) | ridge(qwen4) alone 0.6319
- Negative: best gain +0.0016 < 0.005 threshold (fold std 0.0155). The bigger LLM (4B) is not better than 0.6B. v5 kept; no v6 submission.
- Robustness (src/compare_llm_robust.py): blend gain with FT seeds 0/1/2: +0.0016 / +0.0023 / +0.0017 (4/5 folds each);
  Ridge alone on the main CV (StratifiedGroupKFold 5 x seeds 0,1,2): +qwen06 +0.0022 (9/15), +qwen4 +0.0024 (10/15);
  qwen06 block weight 0.5/1/1.5/2: 0.6534/0.6538/0.6543/0.6534 (weight 1 kept, not tuned). Small but consistent, still < 0.005.
- v6 built as a HEDGE submission (src/submission/make_submission_v6.py): v5 with qwen06 in the Ridge block, weight 1.
  submission_v6.csv passes check_submission; vs v5 Spearman 0.990, 409/417 recommended in common. Plan: select v5 + v6 on Kaggle
  (Kaggle keeps the best selected one on Private); v5 stays the reference in the report.
- Next: fine-tune Qwen3-Embedding-0.6B as a title regressor (src/features/finetune_qwen_colab.py, same folds; compare with src/compare_ft_qwen.py).
- 2026-11-29: v6 submitted on Kaggle, public 0.65590 (v5 0.66093, -0.0050). Public set = 298 papers: within noise (~0.01), consistent
  with a CV gain of ~0.002 that is not detectable. Not used to choose (rule: CV only). v5 stays the main submission; v6 kept as a hedge.

## 2026-11-29 - Fine-tuned Qwen3-Embedding-0.6B (src/features/finetune_qwen_colab.py, src/compare_ft_qwen.py)
- Same folds as v5 FT (checked), 4 epochs, lr 1e-5, batch 16, fp16 autocast, last-token pooling, Colab T4, 1478 s, GPU peak 12.0 GB.
- OOF Spearman: FT qwen 0.630 (FT bge 0.645, FT specter 0.628). Corr FT qwen vs FT bge 0.875, vs FT specter 0.851
  (more diverse than SPECTER2/SciNCL/bge-large, which were >= 0.91).
- Blend CV (folds_ft, 30% cut), diff vs v5 0.6521: FT qwen alone 0.6480 (-0.0041) | v5 + FT qwen 4th 0.2 0.6522 (+0.0001, 2/5)
  | v5 3 FT equal 0.6527 (+0.0005, 4/5) | FT qwen replaces specter 0.6517 (-0.0004) | v6 + FT qwen 4th 0.6541 (+0.0020, 3/5)
  | v6 3 FT equal 0.6537 (+0.0016). v6 alone 0.6538.
- Negative: a bigger, more diverse FT model does not move the blend (FT qwen adds nothing on top of v6). v5 / v6 unchanged.
  Pattern across all experiments: blend gains saturate around +0.002; the limit seems to be the information in titles + venue + year.

## 2026-11-29 - Stacking: learned combination instead of fixed v5 weights (src/compare_stacking.py)
- Level 2 trained on OOF ranks of 4 folds (folds_ft), scored on the 5th, 30% cut. Ridge meta weights (fold 0): ridge 0.87 / FT bge 1.29 / FT specter 1.12
  (i.e. ~26/39/34%, more weight on FT than v5's 50/25/25).
- Score (diff vs v5 0.6521): ridge meta 0.6504 (-0.0017, 4/5 folds but one large loss) | + venue + year 0.6499 (-0.0022)
  | + venue x ranks 0.6472 (-0.0049) | GBM meta 0.6453 (-0.0069) | logistic P(label>=2) meta 0.6498 (-0.0023).
- Negative: fixed simple weights beat every learned combination; more flexible meta-models are worse (overfitting with ~2000 rows).
