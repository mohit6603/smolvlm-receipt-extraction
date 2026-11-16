#!/bin/zsh
# Round 3, step 1 of the fixed selection rule (notes/round3_plan.md): score epochs 3, 4 and 5 of the given run
# folder on dev100 with the round-2 inference settings (run_model.py defaults: src/prompt_short.txt, 934 max new
# tokens, greedy, bf16) at longest edge 2560, with the 500M's own processor (--base-model).
# Usage: score_round3.sh models/ft/<folder> <lr>
set -e
cd "/Users/mohitpatle/Downloads/Project-Receipt Data Extraction Project - SmolVLM"
W="$1"; LR="$2"; NAME=$(basename "$W")
grep -q "^val,5," "$W/train_log.csv" || { echo "no epoch-5 validation row yet: stopping"; exit 1; }
for N in 3 4 5; do
  RUN=dev100_ft_${NAME}_ep$N
  echo "=== $RUN $(date +%H:%M:%S)"
  caffeinate -i -s .venv/bin/python src/run_model.py --split train --names-file splits/dev100.txt --run $RUN \
      --model "$W/epoch$N" --base-model models/SmolVLM-500M-Instruct --longest-edge 2560 > outputs/$RUN.log 2>&1
  tail -1 outputs/$RUN.log
  .venv/bin/python src/evaluate.py --split train --names-file splits/dev100.txt --run $RUN
  .venv/bin/python src/log_experiment.py --run $RUN \
      --change "SmolVLM-500M, full fine-tune incl. vision encoder (grad checkpointing, vision chunk 8), Adafactor lr $LR, longest edge 2560, 5-epoch schedule, epoch $N of 5"
done
echo "=== done $(date +%H:%M:%S)"
head -1 results/experiments.csv
grep -E "full500" results/experiments.csv
