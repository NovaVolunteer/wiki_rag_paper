#!/usr/bin/env bash
# Repeated runs (rounds 2-5) of all five conditions on the same 100 questions.
# Round 1 is the original run in results/. Same settings as round 1: answerer and judge
# defaults, medium effort, k=10 / 15,000-token B-nav budget, judge context "gold".
# Each round writes to results/runN/. Rows that errored (e.g. rate limits) are retried
# with --resume, up to 3 extra passes per round.
set -u
cd "$(dirname "$0")"

count_errors() {
  python -c "
import json, glob, sys
n = 0
for f in glob.glob(sys.argv[1] + '/*.jsonl'):
    n += sum('error' in json.loads(l) for l in open(f, encoding='utf-8') if l.strip())
print(n)" "$1"
}

for r in "${@:-2 3 4 5}"; do
  for r2 in $r; do
    dir="results/run$r2"
    echo "=== round $r2 -> $dir  $(date -Is)"
    # --resume keeps finished rows, so restarting after an interruption never wipes a round
    python eval_conditions.py --condition all --results-dir "$dir" --resume
    for pass in 1 2 3; do
      errs=$(count_errors "$dir")
      echo "--- round $r2: $errs errored rows after pass $((pass - 1))"
      [ "$errs" -eq 0 ] && break
      python eval_conditions.py --condition all --results-dir "$dir" --resume
    done
    echo "=== round $r2 done: $(count_errors "$dir") errored rows  $(date -Is)"
  done
done
