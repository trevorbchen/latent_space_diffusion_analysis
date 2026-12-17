"""PD3 removal-ladder controller (ml6, /dev/shm staging; LADDER_PREREG.md). Rungs from synthetic_ladder.RUNGS, width 256, d in {8, 160}.
Polite GPU gate, tightened after wave 1 (another user's two-GPU job started 80 s before our 3-minute idle check passed and shared GPU 2 with three of
our runs for 10 h): a GPU with none of our jobs is entered only when util < 15% for 10 consecutive polls 60 s apart (30 polls if another user holds
>= 8 GB on it), no other user's compute process holding >= 2 GB on it is younger than 15 min, and we hold fewer than --max_gpus GPUs (default 1: all our jobs on one
GPU, as asked). Once held, slots are filled to the weight budget while >= 10 GB is free. Finished runs are analyzed (20 checkpoints, t = 0.1, 4 threads,
<= 2 at a time) and their intermediate checkpoints deleted (1M kept). Re-launch with a new --rungs list for the next wave; finished runs are skipped and runs still training are adopted (found by command line,
GPU read from their environment), so the controller can be restarted at any time. A rung token may carry a width, e.g. R3@105 (wave-2
parameter-matched controls); the run name then carries _h105 as synthetic_variant_run.py does.
Launch: nohup setsid python3 -u /dev/shm/rshahbab_lsd/code/pd3_controller.py --rungs R1,R2,R3a,R3 --seeds 42,43 > /dev/shm/rshahbab_lsd/logs/pd3_controller.out 2>&1 < /dev/null &
Stop:   kill $(cat /dev/shm/rshahbab_lsd/logs/pd3_controller.pid); pgrep -u $USER -a -f "^/usr/bin/python3 -u .*synthetic_variant_run" | grep "runs/pd[3]" | awk '{print $1}' | xargs -r kill"""
import os, sys, json, time, subprocess, argparse, glob, csv
ap = argparse.ArgumentParser(); ap.add_argument("--rungs", required=True); ap.add_argument("--seeds", default="42,43"); ap.add_argument("--ds", default="160,8"); ap.add_argument("--budget", type=float, default=8.0); ap.add_argument("--gpus", default=None); ap.add_argument("--max_gpus", type=int, default=1); ap.add_argument("--idle_polls", type=int, default=10); a = ap.parse_args()
B = "/dev/shm/rshahbab_lsd"; RUN = f"{B}/code/synthetic_variant_run.py"; ANA = f"{B}/code/synthetic_variant_analyze.py"; OUT = f"{B}/runs/pd3"; LOGS = f"{B}/logs"; AN = f"{B}/analysis/pd3"
STEPS = 1_000_000; EVAL = 50_000; SEEDS = [int(s) for s in a.seeds.split(",")]; DS = [int(d) for d in a.ds.split(",")]; H = 256
RUNGS = a.rungs.split(","); WEIGHT = {"S0": 2.5, "R1": 2.5, "R2": 2.5, "R3a": 1.5, "R3": 1.5, "R4": 1.0, "R5": 1.0, "R6": 1.0, "R7": 1.0, "R8": 1.0}
os.makedirs(OUT, exist_ok=True); os.makedirs(LOGS, exist_ok=True); os.makedirs(AN, exist_ok=True)
open(f"{LOGS}/pd3_controller.pid", "w").write(str(os.getpid())); L = open(f"{LOGS}/pd3_controller.log", "a")
def log(m): L.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n"); L.flush()
ENV = dict(os.environ, PYTHONPATH=f"{B}/stubs", PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=f"{B}/cache", MPLCONFIGDIR=f"{B}/cache/mpl", TORCH_HOME=f"{B}/cache/torch", CUDA_CACHE_PATH=f"{B}/cache/nv", TMPDIR=f"{B}/tmp", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
def spec(tok): r, _, h = tok.partition("@"); return r, (int(h) if h else H)
jobs = [dict(rung=spec(t)[0], h=spec(t)[1], d=d, s=s, w=min(8.0, max(0.5, WEIGHT[spec(t)[0]] * (spec(t)[1] / H) ** 2))) for t in RUNGS for d in DS for s in SEEDS]
TAG = "_".join(RUNGS).replace("@", "h")
def name(j): return f"zeropad_di5_d{j['d']}_g1_n500_s{j['s']}" + (f"_h{j['h']}" if j["h"] != H else "") + f"_lad{j['rung']}"
def rundir(j): return f"{OUT}/{name(j)}"
def finished(j):
    p = f"{rundir(j)}/metrics.jsonl"
    try: return os.path.exists(p) and any(json.loads(l)["step"] == STEPS for l in open(p) if l.strip())
    except Exception: return False
def analyzed(j):
    p = f"{AN}/{name(j)}.csv"
    try: return os.path.exists(p) and sum(1 for _ in open(p)) >= 21
    except Exception: return False
def cmd(j): return [sys.executable, "-u", RUN, "--mode", "zeropad", "--d_latent", str(j["d"]), "--seed", str(j["s"]), "--total_steps", str(STEPS), "--eval_interval", str(EVAL), "--hidden", str(j["h"]), "--device", "cuda", "--out_root", OUT, "--depth", "4", "--heads", "4", "--arch", "ladder", "--rung", j["rung"]]
GPUS = None if a.gpus is None else {int(x) for x in a.gpus.split(",")}
def gpu_state():
    g = {}
    for line in subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines():
        i, u, util, mu, mt = [x.strip() for x in line.split(",")]
        if GPUS is None or int(i) in GPUS: g[int(i)] = dict(uuid=u, util=float(util), free_gb=(float(mt) - float(mu)) / 1024)
    return g
def others(uuid):   # (age in s, MiB) of other users' compute processes on this GPU
    out = []
    for line in subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines():
        u, pid, mem = [x.strip() for x in line.split(",")]
        if u != uuid or int(pid) in running: continue
        try:
            if os.stat(f"/proc/{pid}").st_uid == os.getuid(): continue
            age = float(subprocess.run(["ps", "-o", "etimes=", "-p", pid], capture_output=True, text=True).stdout.strip() or 0)
        except Exception: age = 1e9   # process gone or unreadable: not a just-started job
        out.append((age, float(mem)))
    return out
json.dump({"rungs": RUNGS, "hidden": H, "d_latent": DS, "seeds": SEEDS, "mode": "zeropad", "steps": STEPS, "eval_interval": EVAL, "precision": "fp32", "budget": a.budget, "launched": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f"{OUT}/manifest_{TAG}.json", "w"), indent=1)
pending = [j for j in jobs if not (finished(j) and analyzed(j))]; log(f"controller start pid {os.getpid()} rungs {RUNGS} seeds {SEEDS} d {DS}: {len(jobs)} jobs, {len(pending)} pending, gpus {sorted(gpu_state())}")
running = {}; analyzing = {}; idle_polls = {}
class Adopted:   # a training process started by an earlier controller instance; polled through /proc
    def __init__(self, pid): self.pid = pid
    def poll(self):
        try: return 0 if open(f"/proc/{self.pid}/stat").read().rsplit(")", 1)[1].split()[0] == "Z" else None
        except FileNotFoundError: return 0
for line in subprocess.run(["pgrep", "-u", str(os.getuid()), "-a", "-f", f"^{sys.executable} -u {RUN} "], capture_output=True, text=True).stdout.splitlines():
    pid, _, cl = line.partition(" "); args = cl.split()
    if OUT not in args: continue
    val = lambda flag: args[args.index(flag) + 1] if flag in args else None
    for j in pending:
        if (val("--rung"), val("--d_latent"), val("--seed"), val("--hidden")) == (j["rung"], str(j["d"]), str(j["s"]), str(j["h"])):
            try: gpu = int([e for e in open(f"/proc/{pid}/environ", "rb").read().split(b"\0") if e.startswith(b"CUDA_VISIBLE_DEVICES=")][0].split(b"=")[1])
            except Exception: gpu = -1
            running[int(pid)] = (j, gpu, time.time(), Adopted(int(pid))); pending.remove(j); log(f"adopt gpu{gpu} pid {pid} {name(j)} (w {j['w']})"); break
def launch(j, gpu):
    lp = f"{LOGS}/pd3_{name(j)}.txt"; p = subprocess.Popen(cmd(j), stdout=open(lp, "a"), stderr=subprocess.STDOUT, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)), cwd=B, start_new_session=True)
    running[p.pid] = (j, gpu, time.time(), p); log(f"launch gpu{gpu} pid {p.pid} {j['rung']} d{j['d']} s{j['s']} (w {j['w']})")
def start_analysis(j):
    steps = [str(s) for s in range(EVAL, STEPS + 1, EVAL)]
    p = subprocess.Popen([sys.executable, "-u", ANA, "--runs", rundir(j), "--steps", *steps, "--t_list", "0.1", "--out", f"{AN}/{name(j)}", "--threads", "4"], stdout=open(f"{LOGS}/pd3_analyze_{name(j)}.txt", "a"), stderr=subprocess.STDOUT, env=dict(ENV, OMP_NUM_THREADS="4"), cwd=B, start_new_session=True)
    analyzing[p.pid] = (j, time.time(), p); log(f"analyze start pid {p.pid} {name(j)}")
to_analyze = [j for j in jobs if finished(j) and not analyzed(j)]
while pending or running or to_analyze or analyzing:
    for pid in list(running):
        j, gpu, t0, p = running[pid]; rc = p.poll()
        if rc is not None:
            del running[pid]; ok = finished(j); log(f"exit gpu{gpu} pid {pid} {name(j)} rc={rc} {'OK' if ok else 'INCOMPLETE'} {(time.time()-t0)/60:.1f} min")
            if ok: to_analyze.append(j)
    for pid in list(analyzing):
        j, t0, p = analyzing[pid]; rc = p.poll()
        if rc is not None:
            del analyzing[pid]; ok = analyzed(j); log(f"analyze exit pid {pid} {name(j)} rc={rc} {'OK' if ok else 'FAILED'} {(time.time()-t0)/60:.1f} min")
            if ok:
                n = 0
                for f in glob.glob(f"{rundir(j)}/samples/model_step*.pt"):
                    if not f.endswith(f"model_step{STEPS:08d}.pt"): os.remove(f); n += 1
                log(f"pruned {n} intermediate checkpoints of {name(j)}")
            else: log(f"analysis FAILED for {name(j)}; checkpoints kept for a manual rerun")
    while to_analyze and len(analyzing) < 2: start_analysis(to_analyze.pop(0))
    if pending:
        g = gpu_state()
        for i in sorted(g):
            mine = [v for v in running.values() if v[1] == i]; load = sum(v[0]["w"] for v in mine)
            if not mine:
                if len({v[1] for v in running.values()}) >= a.max_gpus: continue   # we already hold our share of GPUs
                o = others(g[i]["uuid"]); recent = any(age < 900 and mem >= 2048 for age, mem in o); big = any(mem >= 8192 for _, mem in o)   # a young process holding >= 2 GB is a job starting up; sub-2 GB short-lived processes are not
                idle_polls[i] = idle_polls.get(i, 0) + 1 if (g[i]["util"] < 15 and not recent) else 0
                if idle_polls[i] < (3 * a.idle_polls if big else a.idle_polls): continue
                log(f"gate open gpu{i}: util < 15% for {idle_polls[i]} polls, {len(o)} other process(es) holding {sum(m for _, m in o):.0f} MiB, none >= 2 GB younger than 15 min")
            while pending and load + pending[0]["w"] <= a.budget and g[i]["free_gb"] >= 10:
                j = pending.pop(0); launch(j, i); load += j["w"]; g[i]["free_gb"] -= 3
    time.sleep(60)
rows = []; header = None
for p in sorted(glob.glob(f"{AN}/*.csv")):
    r = list(csv.DictReader(open(p))); rows += r; header = header or (list(r[0].keys()) if r else None)
if header:
    with open(f"{AN}_all.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=header); w.writeheader(); w.writerows(rows)
log(f"WAVE DONE rungs {RUNGS}: {sum(finished(j) for j in jobs)}/{len(jobs)} finished, {sum(analyzed(j) for j in jobs)} analyzed; {len(rows)} rows in {AN}_all.csv"); open(f"{OUT}/DONE_{TAG}", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
