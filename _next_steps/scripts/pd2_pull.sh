#!/bin/zsh
# Mirrors the PD2 DiT relaunch (ml7, disk staging /overflow/rshahbab_lsd) to the Mac every 30 min: analysis CSVs + logs only, no checkpoints.
# Written 2026-12-17 after the ml7 RAM-disk staging was wiped with 26 runs in flight; the 34 earlier CSVs were restored to the node from this mirror.
# Launch: nohup zsh _next_steps/scripts/pd2_pull.sh > _next_steps/pd2_runs/puller_ml7.log 2>&1 &    Stop: kill $(cat _next_steps/pd2_runs/puller_ml7_pid.txt)
cd /Users/ryan/Desktop/latent_space_diffusion_analysis; setopt +o nomatch
D=_next_steps/pd2_runs; mkdir -p $D/analysis/ml7 $D/logs/ml7; echo $$ > $D/puller_ml7_pid.txt
while true; do
  rsync -az --timeout=120 ml7:/overflow/rshahbab_lsd/analysis/pd2/ $D/analysis/ml7/ 2>&1 | tail -1
  rsync -az --timeout=120 --exclude 'pd2_analyze_*' ml7:/overflow/rshahbab_lsd/logs/ $D/logs/ml7/ 2>&1 | tail -1
  rsync -az --timeout=120 ml7:/overflow/rshahbab_lsd/runs/pd2/DONE_ml7 $D/DONE_ml7 2>/dev/null
  n=$(ls $D/analysis/ml7/*.csv 2>/dev/null | wc -l | tr -d ' ')
  echo "$(date '+%Y-%m-%d %H:%M %Z') pulled: $n CSVs; $(tail -1 $D/logs/ml7/pd2_controller.log 2>/dev/null)"
  [ -f $D/DONE_ml7 ] && { echo "DONE_ml7 present; final pull complete"; break; }
  sleep 1800
done
