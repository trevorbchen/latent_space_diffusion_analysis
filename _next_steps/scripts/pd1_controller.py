"""Phase-diagram wave 1 controller (ml6, /dev/shm staging). Keeps SLOTS processes per GPU; cost-descending (LPT) order; skips finished runs.
Launch on the node:  nohup setsid python3 -u /dev/shm/rshahbab_lsd/code/pd1_controller.py > /dev/shm/rshahbab_lsd/logs/pd1_controller.out 2>&1 &
Stop:  kill $(cat /dev/shm/rshahbab_lsd/logs/pd1_controller.pid); pkill -u $USER -f 'synthetic_variant_run.py .* --out_root /dev/shm/rshahbab_lsd/runs/pd1'"""
import os, sys, json, time, subprocess, itertools
B = "/dev/shm/rshahbab_lsd"; RUN = f"{B}/code/synthetic_variant_run.py"; OUT = f"{B}/runs/pd1"; LOGS = f"{B}/logs"
GPUS = [0, 1]; SLOTS = 10; STEPS = 1_000_000; EVAL = 50_000
HS = [2048, 1024, 512, 256, 128, 64]; DS = [160, 80, 40, 16, 8]; SEEDS = [42, 43, 44]
os.makedirs(OUT, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
open(f"{LOGS}/pd1_controller.pid", "w").write(str(os.getpid()))
L = open(f"{LOGS}/pd1_controller.log", "a")
def log(m): L.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n"); L.flush()
ENV = dict(os.environ, PYTHONPATH=f"{B}/stubs", PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=f"{B}/cache", MPLCONFIGDIR=f"{B}/cache/mpl",
           TORCH_HOME=f"{B}/cache/torch", CUDA_CACHE_PATH=f"{B}/cache/nv", TMPDIR=f"{B}/tmp", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
def rundir(h, d, s): return f"{OUT}/zeropad_di5_d{d}_g1_n500_s{s}" + (f"_h{h}" if h != 256 else "")
def finished(h, d, s):
    p = f"{rundir(h, d, s)}/metrics.jsonl"
    if not os.path.exists(p): return False
    try: return any(json.loads(l)["step"] == STEPS for l in open(p) if l.strip())
    except Exception: return False
jobs = [(h, d, s) for h in HS for d in DS for s in SEEDS]
json.dump({"grid": {"hidden": HS, "d_latent": DS, "seeds": SEEDS, "mode": "zeropad", "d_intrinsic": 5, "n": 500, "steps": STEPS, "eval_interval": EVAL, "precision": "fp32", "gpus": GPUS, "slots_per_gpu": SLOTS}}, open(f"{OUT}/manifest.json", "w"), indent=1)
pending = [j for j in jobs if not finished(*j)]; log(f"controller start pid {os.getpid()}: {len(jobs)} jobs, {len(pending)} pending, {len(jobs)-len(pending)} already finished")
running = {}  # pid -> (job, gpu, t0, proc)
def launch(job, gpu):
    h, d, s = job; lp = f"{LOGS}/pd1_h{h}_d{d}_s{s}.txt"
    cmd = [sys.executable, "-u", RUN, "--mode", "zeropad", "--d_latent", str(d), "--seed", str(s), "--total_steps", str(STEPS), "--eval_interval", str(EVAL), "--hidden", str(h), "--device", "cuda", "--out_root", OUT]
    p = subprocess.Popen(cmd, stdout=open(lp, "a"), stderr=subprocess.STDOUT, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)), cwd=B, start_new_session=True)
    running[p.pid] = (job, gpu, time.time(), p); log(f"launch gpu{gpu} pid {p.pid} h{h} d{d} s{s}")
while pending or running:
    for pid in list(running):
        job, gpu, t0, p = running[pid]; rc = p.poll()
        if rc is not None:
            del running[pid]; h, d, s = job; ok = finished(h, d, s)
            log(f"exit gpu{gpu} pid {pid} h{h} d{d} s{s} rc={rc} {'OK' if ok else 'INCOMPLETE'} {(time.time()-t0)/60:.1f} min")
            if not ok and rc != 0: pass  # no auto-retry; incomplete runs are re-queued by restarting the controller
    for gpu in GPUS:
        while pending and sum(1 for v in running.values() if v[1] == gpu) < SLOTS:
            launch(pending.pop(0), gpu)
    time.sleep(30)
log("ALL DONE: " + f"{sum(finished(*j) for j in jobs)}/{len(jobs)} finished"); open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
