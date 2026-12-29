#!/bin/sh
# Trains one continuation run to epoch 90 and scores it, unattended.
#
#   nohup sh scripts/overnight_continuation.sh w16-warm-canonical-signed-e90 > /dev/null 2>&1 &
#
# Run from the repository root, after the config was written by
# scripts/make_ladder_configs.py --local $CONFIGS --epochs 90 and the
# starting latest.pth.tar was copied into the run folder (README 9.17).
# Everything is appended to overnight-<run>.log; the last line says
# OVERNIGHT DONE.  A step that fails is logged and the next one is tried.
set -u
N=${1:?name of the run, e.g. w16-warm-canonical-signed-e90}
ROOT=${ROOT:-/home/user/Documents/dhvanil/RnD}
L=${L:-$ROOT/runs/pretrain_3/ladder}
D=${D:-$ROOT/datasets/DAVIS}
T=${T:-$ROOT/checkpoints/vjepa2_1_vitb_dist_vitG_384.pt}
CONFIGS=${CONFIGS:-configs/train_3/local-e90}
LOG=overnight-$N.log
STUDY="python -m evals.input_format_study.run"

say() { echo "=== $(date '+%F %T') $*" >> "$LOG"; }
step() {  # step <name> <command...>: run it, log whether it worked
    name=$1; shift
    say "start: $name"
    if "$@" >> "$LOG" 2>&1; then say "ok: $name"; else say "FAILED: $name"; fi
}

[ -f "$CONFIGS/$N.yaml" ] || { say "no config $CONFIGS/$N.yaml"; exit 1; }
[ -f "$L/$N/latest.pth.tar" ] || { say "no starting weights in $L/$N"; exit 1; }

# 1. wait for a study command that is still using the GPU
while pgrep -f "evals.input_format_study.run" > /dev/null; do sleep 60; done

# 2. train
say "start: training $N"
python -m app.main --fname "$CONFIGS/$N.yaml" --devices cuda:0 >> "$N.log" 2>&1
say "training exited with $?"
say "interval sampling line of the training log:"
grep -m1 "interval sampling:" "$N.log" >> "$LOG" 2>&1

# 3. score the checkpoints that exist
for e in e69 e79 e89; do
    [ -f "$L/$N/$e.pth.tar" ] || { say "no $e.pth.tar, skipped"; continue; }
    case "$N" in w17-*) continue ;; esac  # its pair lies behind the token; these three ask about the pair ahead
    step "clocksign $e" $STUDY clocksign --run "$L/$N" --checkpoint $e.pth.tar --teacher "$T" --davis "$D" --out "$L/clocksign"
    step "realvideo $e" $STUDY realvideo --run "$L/$N" --checkpoint $e.pth.tar --teacher "$T" --davis "$D" --out "$L/realvideo"
    step "by place $e" $STUDY reanalyse --tokens "$L/realvideo/g0_realvideo_${N}_${e}_tokens.npz" --tag places --out "$L/realvideo/reanalyse"
done
if [ -f "$L/$N/e89.pth.tar" ]; then
    case "$N" in w17-*) ;; *)
    step "alone e89" $STUDY realvideo --run "$L/$N" --checkpoint e89.pth.tar --teacher "$T" --davis "$D" --out "$L/realvideo" --alone ;; esac
    step "tracking e89" $STUDY tracking --run "$L/$N" --checkpoint e89.pth.tar --out "$L/$N/g1" --davis "$D" --formats F0,F3,F5
    step "velocity e89" $STUDY velocity --run "$L/$N" --checkpoint e89.pth.tar --out "$L/$N/g1" --davis "$D"
fi
say "OVERNIGHT DONE"
