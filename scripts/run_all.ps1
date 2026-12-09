# run_all.ps1 - reproduce the validation results and the selected submission (run from the repo root)
# Requires data/processed/embeddings/*.npy (computed on Google Colab, see README)
$t0 = Get-Date
function Run { py -3.12 -m @args; if ($LASTEXITCODE -ne 0) { throw "failed: $args" } }
Run src.experiments.compare_embeddings
Run src.experiments.tune_v3
Run src.submission.make_submission_v3
Run src.submission.check_submission submission_v3.csv
Run src.submission.make_submission_v5
Run src.submission.check_submission submission_v5.csv
Run src.analyze_errors
"total runtime: {0:N0}s" -f ((Get-Date) - $t0).TotalSeconds
