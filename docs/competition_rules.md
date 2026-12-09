# Competition and assignment rules - reference (G3 Team)
Last updated: 2026-12-01. Source: Kaggle Overview / Evaluation / Rules pages + professor e-mails + LMS announcement.

## 1. Competition
- Kaggle "Assignment Data Mining - 261", course CO3029, professor Vu Ngoc Tu (tuvn@hcmut.edu.vn).
- Train: 2,494 papers with Label 1-5. Test: 596 papers (hidden labels). Columns: id, title, venue, year, authors, doi.
- Labels = reading preferences of ONE researcher: 1 = "do not read", 2-5 = increasing priority.
- Test split: Public 298 papers / Private 298 papers, scored independently (not averaged). Final ranking = Private only.
- Submissions: 3 per day. Final selected submissions: 3 (per Kaggle page). If none selected, Kaggle selects automatically.
- Deadline: Kaggle competition 15 December 2026. Report (PDF) and GitHub repository: 20 December 2026, submitted by one member for the team (professor e-mail).
- Internal plan: report draft by 1 Dec; README + reproduction test by 8 Dec; select the 3 final submissions and record the final commit hash by 14 Dec (one day of margin).

## 2. Submission format
- CSV with exactly the columns id,priority; one row per test id (596 rows), each id exactly once.
- Priority must be finite and nonnegative. 0 = not recommended. Higher = read earlier. Any scale ([0, 10] recommended).
- Evaluator, within each split: drops priority 0, sorts by descending priority, ties broken by ascending id AS TEXT, positions start at 1.
- We use unique priorities to avoid ties.

## 3. Metric (confirmed by the professor by e-mail on 2026-11-05)
- Score = 2QR / (Q + R) (harmonic mean). 0 if Q or R is 0.
- Q (relevance) = sum(w_r * g_r) / sum(w_r) over the m recommended papers; g = (label - 1) / 4; w_r = 1 / log2(r + 1).
  A recommended label-1 paper adds 0 gain but still adds its weight to the denominator. Q is NOT normalized by an ideal ranking.
- R (coverage) = recommended papers with label >= 2 / all papers with label >= 2 in the split.
- Title similarity is NOT part of the metric (the Overview mentions it, the Evaluation page and the professor say no).
- Trade-off: dropping more papers raises Q but lowers R. We drop 30% (plateau 0.30-0.40 in CV).
- Our implementation: comp_score() in src/compare_*.py.

## 4. Assignment grade
- A = 0.60 L + 0.40 R, all on 0-10, rounded to the nearest 0.5. (The "60/40" is NOT part of the Kaggle metric.)
- L = ranking grade from the final PRIVATE position among eligible course teams only.
  For N teams, the cutoffs are ceil(p x N): top 10% = 10.0 | 20% = 9.5 | 30% = 9.0 | 40% = 8.75 | 50% = 8.5 | 60% = 8.25 | 70% = 8.0 | 80% = 7.75 | 90% = 7.5 | 100% = 7.0.
  Public score below the baseline public score (0.60953) => L = 6.5.
  Example N = 22: ranks 1-3 => 10, 4-5 => 9.5, 6-7 => 9.0, 8-9 => 8.75, 10-11 => 8.5, 12-14 => 8.25, 15-16 => 8.0, 17-18 => 7.75, 19-20 => 7.5, 21-22 => 7.0.
  Exact ties on the underlying Private score get the same grade (rounded display values do not count as a tie).
- Grades announced about 2 weeks after the assignment ends.

## 5. Report rubric (R, out of 10)
1. Presentation and clarity (1.0): structure, terminology, readable figures/tables, citations.
2. Problem formulation and domain understanding (1.5): stakeholder, reading needs, inputs/outputs, constraints, meaning of relevance and coverage, link between metric and practical goal.
3. Data analysis (1.5): distributions, missing values, duplicates, label imbalance, metadata and text, relationships; justify cleaning/representation with evidence.
4. Insights (1.5): specific supported findings; separate observations from assumptions; implications and testable expectations.
5. Solution design and implementation (2.0): justify approach, link to insights, how priorities are produced, preprocessing, representation, algorithms, settings; substantive taught method; reproducible from GitHub.
6. Evaluation, error analysis, fairness (2.0): justified validation + competition metric; baseline under same conditions; Q and R separately; ranking failures and representative errors; leakage, sampling bias, leaderboard overfitting, variability/uncertainty.
7. Conclusions (0.5): what the evidence supports, link to the need, limitations, what generalizes, next steps.
- Required storyline: domain -> data analysis -> insights -> solution choices -> implementation -> evaluation -> conclusions. Explain WHY each major choice answers a finding.
- Tool lists, unexplained plots and leaderboard screenshots do not count as analysis.
- Format: PDF is the only requirement (professor e-mail). The report describes only the main submission (v5).

## 6. Required deliverables
- Valid Kaggle submission + final selected submission(s). Keep the EXACT submitted CSV.
- GitHub repo with the code (private OK if tuvn@hcmut.edu.vn has access).
- Report: GitHub URL, final commit hash, Kaggle team name, members' names + student IDs, individual contributions, submission identifier(s).
- README must contain: input files and external data (sources, preparation); environment, dependency versions, seeds; exact commands to train and generate id,priority; local validation procedure and expected results; how to reproduce the selected submission; hardware, runtime, limitations.
- Results that cannot be reproduced cannot get full credit for implementation and evaluation.

## 7. Integrity and fair evaluation
- At least one taught method used substantively (classification, regression, clustering, itemsets). Ours: Ridge regression (50% of the final blend).
- Teams: max 5 members in the Rules; our team has 6 with the professor's permission (e-mail, mentioned in the report).
- Forbidden: hand/AI labelling of the test (no zero-shot LLM, no pseudo-labelling), obtaining hidden labels, building an answer key, recovering the Public/Private membership, using leaderboard feedback to infer labels, sharing code or submissions between teams.
- Allowed if cited and explained: public external data, pretrained models, third-party code (OSI-licensed).
- Must disclose any unsupervised use of test metadata (ours: the "Proceedings" title rule on 14 test titles).
- Compare methods on the same folds and the same scoring; explain how duplicates are handled (ours: groups = normalized title).
- Report component scores and failures, not only the best total. Repeated Public tuning is not evidence of generalization.

## 8. Our status (update when it changes)
- Team: G3 Team - Ayoub Er Rabhi, Khanh Vo Ngoc Bao, Marc Olivier Karl Sauce, Mossab Jellouli, My Tran Ha, Dat Nguyen Tien. Student IDs: see README.
- Best version: v5 (rank blend 0.5 Ridge + 0.25 FT bge + 0.25 FT specter, drop 30%, Proceedings rule). CV 0.6521, Public 0.66093. Script make_submission_v5.py, commit 8ffc7ef.
- v5 components (fixed folds): Q 0.5252, R 0.8605. Venue-mean baseline: 0.5444. Ridge alone: 0.6441.
- Public leaderboard 2026-11-05: 14th / 22 (1st 0.68281). Public noise ~0.02 (std).
- Experiments stopped on 2026-11-05 (citations, seeds, classifier cut, SPECTER2/SciNCL all negative). Last commit before this file: 413d152 (error analysis).
- Before 15 Dec: final selection of the submissions on Kaggle (v5 first). Before 20 Dec: final commit hash in the report.

## 8. LMS announcement (start of the assignment, added 2026-11-29)
- Kaggle account registered with the HCMUT e-mail address (mandatory).
- Share e-mail / contact information with the competition host on Kaggle; accounts that do not are treated as anonymous
  and get no competition grade. Each of the 6 members must do it.
- Teams of up to five (our 6-member team: professor's permission, see section 7).
- Deliverables: Kaggle id,priority CSV for all 596 test papers (0 = not recommended, higher = read earlier);
  report (data analysis, methods, validation, results, insights); GitHub repo with code + instructions to reproduce the final submission.
- Grade: 60% Private leaderboard ranking grade + 40% report grade; the raw Kaggle score is not the course grade.
