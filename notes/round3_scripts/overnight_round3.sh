#!/bin/zsh
# Overnight chain for round 3, version 2 (after the epoch-1 learning-rate rule failed for lr 1e-3: 0.1472 > 0.1323).
# Detached from the assistant's session. Steps, as in notes/round3_plan.md:
# 1. train lr 3e-4 for its first epoch (any run that dies is relaunched with --resume, at most 4 times in all);
# 2. compare the epoch-1 validation losses of lr 1e-3 and lr 3e-4; the lower one is the winner;
# 3. continue the winner to 5 epochs; 4. score its epochs 3-5 on dev100;
# 5. select, freeze, test once if it qualifies, score, compare, commit (round3_select_and_test.py).
SP="/Users/mohitpatle/Downloads/Project-Receipt Data Extraction Project - SmolVLM/notes/round3_scripts"
ROOT="/Users/mohitpatle/Downloads/Project-Receipt Data Extraction Project - SmolVLM"
LOG="$SP/overnight_round3.log"
A="models/ft/full500_vision_2560_5ep"          # lr 1e-3, stopped after epoch 1 (safety copy at step 125)
B="models/ft/full500_vision_2560_5ep_lr3e-4"   # lr 3e-4
cd "$ROOT"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }
train() {  # $1 out folder, $2 lr, $3 "" or --resume
  PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 caffeinate -i -s .venv/bin/python src/finetune.py --out "$1" \
      --base-model models/SmolVLM-500M-Instruct --method full --train-vision --grad-checkpoint --vision-chunk 8 \
      --optimizer adafactor --lr "$2" --epochs 5 --longest-edge 2560 ${=3} >> "$SP/train_$(basename "$1").log" 2>&1
  log "training $1 (lr $2 $3) exited with $?"
}
relaunches=0
wait_for_val() {  # $1 folder, $2 epoch, $3 lr: keep the run alive until its validation row for epoch $2 exists
  until grep -q "^val,$2," "$1/train_log.csv" 2>/dev/null; do
    if ! pgrep -f "finetune.py --out $1 " >/dev/null; then
      if [ $relaunches -ge 4 ]; then log "giving up: 4 launches used"; exit 1; fi
      relaunches=$((relaunches + 1))
      if [ -e "$1/train_log.csv" ]; then log "$1 not running: launch $relaunches, --resume"; train "$1" "$3" "--resume" &
      else log "$1 not running: launch $relaunches, fresh"; train "$1" "$3" "" & fi
      sleep 120
    fi
    sleep 60
  done
}
val1() { grep "^val,1," "$1/train_log.csv" | cut -d, -f4; }
log "chain v2 started (pid $$): lr 3e-4 trial"
wait_for_val "$B" 1 3e-4
vA=$(val1 "$A"); vB=$(val1 "$B")
log "epoch-1 validation loss: lr 1e-3 $vA, lr 3e-4 $vB"
if awk "BEGIN{exit !($vB < $vA)}"; then W="$B"; LR=3e-4; log "winner lr 3e-4 ($B): it continues to 5 epochs"
else W="$A"; LR=1e-3; log "winner lr 1e-3 ($A): stopping the 3e-4 run, resuming $A"
  pkill -f "finetune.py --out $B "; sleep 10
fi
awk "BEGIN{exit !(($vA > 0.1323) && ($vB > 0.1323))}" && log "both above 0.1323: continuing the lower one anyway (plan amendment of 21:45); the 87.86% dev100 bar decides the test"
echo "{\"lr_1e-3_epoch1\": $vA, \"lr_3e-4_epoch1\": $vB, \"winner\": \"$W\", \"lr\": \"$LR\"}" > "$SP/lr_rule.json"
wait_for_val "$W" 5 "$LR"
log "training finished: $(grep '^val,' "$W/train_log.csv" | cut -d, -f2,4 | tr '\n' ' ')"
log "scoring epochs 3-5 on dev100"
zsh "$SP/score_round3.sh" "$W" "$LR" >> "$LOG" 2>&1 || { log "dev100 scoring FAILED"; exit 1; }
log "selection, freeze and test"
.venv/bin/python "$SP/round3_select_and_test.py" "$W" "$LR" >> "$LOG" 2>&1 || { log "select/test step FAILED"; exit 1; }
log "chain finished"
