#!/usr/bin/env bash
# Reproduces every number, table and figure of the paper from the released inputs.
# CPU only; about 15 minutes on a recent machine. Outputs go to results/.
set -euo pipefail
cd "$(dirname "$0")/evaluation"
for s in 01_grouped_split 02_main_results 03_codebert_seeds 04_temporal_split \
         05_operating_points 06_crpwarner_timeouts 07_external_projects 08_figures; do
  echo "== $s"
  python3 "$s.py" | tee "../results/log_$s.txt"
done
