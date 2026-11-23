#!/bin/zsh
# Round 5, step 1 of the fixed selection rule (notes/round5_plan.md): score epochs 3, 4 and 5 on dev100 with the OCR
# text (--ocr-txt-dir ocr_dataset/train) and otherwise the round-2/4 inference settings (run_model.py defaults:
# src/prompt_short.txt, 934 max new tokens, greedy, bf16) at longest edge 2560, 256M processor (the default).
set -e
cd "/Users/mohitpatle/Downloads/Project-Receipt Data Extraction Project - SmolVLM"
W="models/ft/full256_rapidocr_2560_5ep"; NAME=$(basename "$W")
grep -q "^val,5," "$W/train_log.csv" || { echo "no epoch-5 validation row yet: stopping"; exit 1; }
for N in 3 4 5; do
  RUN=dev100_ft_${NAME}_ep$N
  echo "=== $RUN $(date +%H:%M:%S)"
  caffeinate -i -s .venv/bin/python src/run_model.py --split train --names-file splits/dev100.txt --run $RUN \
      --model "$W/epoch$N" --longest-edge 2560 --ocr-txt-dir ocr_dataset/train > outputs/$RUN.log 2>&1
  tail -1 outputs/$RUN.log
  .venv/bin/python src/evaluate.py --split train --names-file splits/dev100.txt --run $RUN
  .venv/bin/python src/log_experiment.py --run $RUN \
      --change "round 5: SmolVLM-256M + the user's RapidOCR row text in the prompt, full fine-tune incl. vision encoder (vision chunk 8), AdamW lr 2e-5, longest edge 2560, 5-epoch schedule, epoch $N of 5"
done
echo "=== done $(date +%H:%M:%S)"
grep -E "full256_rapidocr" results/experiments.csv
