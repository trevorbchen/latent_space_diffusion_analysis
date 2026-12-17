#!/bin/zsh
# Mirrors phase-diagram wave-1 results from ml6 /dev/shm (volatile) to the Mac every 30 min; model checkpoints excluded (pruned on-node after analysis).
# Launch: nohup zsh _next_steps/scripts/pd1_pull.sh > _next_steps/pd1_runs/puller.log 2>&1 &    Stop: kill $(cat _next_steps/pd1_runs/puller_pid.txt)
cd /Users/ryan/Desktop/latent_space_diffusion_analysis; setopt +o nomatch
D=_next_steps/pd1_runs; mkdir -p $D/runs $D/logs; echo $$ > $D/puller_pid.txt
while true; do
  rsync -az --timeout=120 --exclude 'model_step*.pt' --exclude 'gen_step*.npy' ml6:/dev/shm/rshahbab_lsd/runs/pd1/ $D/runs/ 2>&1 | tail -2
  rsync -az --timeout=120 ml6:/dev/shm/rshahbab_lsd/logs/ $D/logs/ 2>&1 | tail -2
  mkdir -p _next_steps/rl2_runs; rsync -az --timeout=120 --exclude 'samples/' ml6:/dev/shm/rshahbab_lsd/runs/rl2/ _next_steps/rl2_runs/ 2>&1 | grep -v 'No such file' | tail -2
  n=$(ls -d $D/runs/zeropad* 2>/dev/null | wc -l | tr -d ' '); f=$(grep -l '"step": 1000000' $D/runs/zeropad*/metrics.jsonl 2>/dev/null | wc -l | tr -d ' ')
  echo "$(date '+%Y-%m-%d %H:%M %Z') pulled: $n run dirs, $f finished; $(tail -1 $D/logs/pd1_controller.log 2>/dev/null)"
  [ -f $D/runs/DONE ] && [ -f _next_steps/rl2_runs/DONE ] && { echo "both DONE markers present; final pull complete"; break; }
  sleep 1800
done
