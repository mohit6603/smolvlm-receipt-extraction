#!/bin/zsh
# Round 5 chain (notes/round5_plan.md), detached from the assistant's session; started as
# `caffeinate -i -s zsh notes/round5_scripts/overnight_round5.sh` so the Mac stays awake between steps:
# 1. rebuild finetune_ocr5/ from ocr_dataset/train/ (the user's RapidOCR text);
# 2. train SmolVLM-256M with the OCR text for 5 epochs (a run that dies is relaunched with --resume, at most 4 launches);
# 3. score epochs 3-5 on dev100 with the OCR text (score_round5.sh);
# 4. select; if the best epoch beats 90.29%: freeze, test once on the 360, score, compare, commit
#    (round5_select_and_test.py).
ROOT="/Users/mohitpatle/Downloads/Project-Receipt Data Extraction Project - SmolVLM"
SP="$ROOT/notes/round5_scripts"
LOG="$SP/overnight_round5.log"
W="models/ft/full256_rapidocr_2560_5ep"
cd "$ROOT"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }
train() {  # $1 "" or --resume
  PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py --out "$W" \
      --train finetune_ocr5/train.jsonl --val finetune_ocr5/val.jsonl --method full --train-vision --grad-checkpoint \
      --vision-chunk 8 --lr 2e-5 --epochs 5 --longest-edge 2560 ${=1} >> "$SP/train_$(basename "$W").log" 2>&1
  log "training $W ($1) exited with $?"
}
log "chain started (pid $$)"
.venv/bin/python src/make_finetune_data.py --ocr-txt-dir ocr_dataset/train --out finetune_ocr5 >> "$LOG" 2>&1 \
    || { log "make_finetune_data FAILED"; exit 1; }
relaunches=0
until grep -q "^val,5," "$W/train_log.csv" 2>/dev/null; do
  if ! pgrep -f "finetune.py --out $W " >/dev/null; then
    if [ $relaunches -ge 4 ]; then log "giving up: 4 launches used"; exit 1; fi
    relaunches=$((relaunches + 1))
    if [ -e "$W/train_log.csv" ]; then log "$W not running: launch $relaunches, --resume"; train "--resume" &
    else log "$W not running: launch $relaunches, fresh"; train "" & fi
    sleep 120
  fi
  sleep 60
done
log "training finished: $(grep '^val,' "$W/train_log.csv" | cut -d, -f2,4 | tr '\n' ' ')"
log "scoring epochs 3-5 on dev100"
zsh "$SP/score_round5.sh" >> "$LOG" 2>&1 || { log "dev100 scoring FAILED"; exit 1; }
log "selection, freeze and test"
.venv/bin/python "$SP/round5_select_and_test.py" >> "$LOG" 2>&1 || { log "select/test step FAILED"; exit 1; }
log "chain finished"
