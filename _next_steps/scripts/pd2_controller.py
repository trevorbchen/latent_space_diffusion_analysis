"""PD2 polite queue controller v2 (2026-12-17): same job grid as v1, staging root selectable (--root), the ladder controller's gate.
--node ml7: DiT-lite width sweep (h 64..512 x d 8..160 x 3 seeds). --node ml6: MLP h 4096 wave. Any node can be given --jobs dit|mlp4096|both.
A job counts as done when its analysis CSV (>= 21 rows) exists in <root>/analysis/pd2, so mirrored CSVs restored there are skipped (v1 also
required the run's metrics.jsonl, which the ml7 wipe of 2026-12-17 took with it).
GPU gate (as scripts/pd3_controller.py): hold at most --max_gpus GPUs (default 1); enter a GPU with none of our jobs only after --idle_polls
consecutive 60 s polls of util < 15% (3x that if another user holds >= 8 GB there) and no other user's compute process holding >= 2 GB younger
than 15 min. Once held, slots are filled to the weight budget while >= 10 GB is free. Finished runs are analyzed (20 checkpoints, t = 0.1,
4 threads, <= 2 at a time) and their intermediate checkpoints deleted (1M kept). Runs still training from an earlier controller are adopted.
Launch (ml7): nohup setsid /usr/bin/python3 -u /overflow/rshahbab_lsd/code/pd2_controller.py --node ml7 --root /overflow/rshahbab_lsd > /overflow/rshahbab_lsd/logs/pd2_controller.out 2>&1 < /dev/null &
Stop:   kill $(cat <root>/logs/pd2_controller.pid); pkill -u $USER -f "synthetic_variant_run.py .*runs/pd2" """
import os, sys, json, time, subprocess, argparse, glob, csv
ap = argparse.ArgumentParser(); ap.add_argument("--node", required=True); ap.add_argument("--jobs", default=None); ap.add_argument("--budget", type=float, default=8.0)
ap.add_argument("--root", default="/dev/shm/rshahbab_lsd"); ap.add_argument("--gpus", default=None); ap.add_argument("--max_gpus", type=int, default=1); ap.add_argument("--idle_polls", type=int, default=10); a = ap.parse_args()
B = a.root; RUN = f"{B}/code/synthetic_variant_run.py"; ANA = f"{B}/code/synthetic_variant_analyze.py"; OUT = f"{B}/runs/pd2"; LOGS = f"{B}/logs"; AN = f"{B}/analysis/pd2"
STEPS = 1_000_000; EVAL = 50_000; SEEDS = [42, 43, 44]; DS = [160, 80, 40, 16, 8]
for d in (OUT, LOGS, AN, f"{B}/cache/mpl", f"{B}/cache/torch", f"{B}/cache/nv", f"{B}/tmp"): os.makedirs(d, exist_ok=True)
open(f"{LOGS}/pd2_controller.pid", "w").write(str(os.getpid())); L = open(f"{LOGS}/pd2_controller.log", "a")
def log(m): L.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n"); L.flush()
ENV = dict(os.environ, PYTHONPATH=f"{B}/stubs", PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=f"{B}/cache", MPLCONFIGDIR=f"{B}/cache/mpl", TORCH_HOME=f"{B}/cache/torch", CUDA_CACHE_PATH=f"{B}/cache/nv", TMPDIR=f"{B}/tmp", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
kind = a.jobs or {"ml7": "dit", "ml6": "mlp4096"}[a.node]
jobs = []
if kind in ("dit", "both"):
    for h, w in ((512, 2.5), (256, 2.0), (128, 1.5), (64, 1.0)):
        for d in DS:
            for s in SEEDS: jobs.append(dict(arch="dit", h=h, d=d, s=s, w=w))
if kind in ("mlp4096", "both"):
    for d in DS:
        for s in SEEDS: jobs.append(dict(arch="mlp", h=4096, d=d, s=s, w=3.0))
def name(j): return f"zeropad_di5_d{j['d']}_g1_n500_s{j['s']}" + (f"_h{j['h']}" if j["h"] != 256 else "") + ("_adit_T8_L4" if j["arch"] == "dit" else "")
def rundir(j): return f"{OUT}/{name(j)}"
def finished(j):
    p = f"{rundir(j)}/metrics.jsonl"
    try: return os.path.exists(p) and any(json.loads(l)["step"] == STEPS for l in open(p) if l.strip())
    except Exception: return False
def analyzed(j):
    p = f"{AN}/{name(j)}.csv"
    try: return os.path.exists(p) and sum(1 for _ in open(p)) >= 21
    except Exception: return False
def cmd(j):
    c = [sys.executable, "-u", RUN, "--mode", "zeropad", "--d_latent", str(j["d"]), "--seed", str(j["s"]), "--total_steps", str(STEPS), "--eval_interval", str(EVAL), "--hidden", str(j["h"]), "--device", "cuda", "--out_root", OUT]
    if j["arch"] == "dit": c += ["--arch", "dit", "--tokens", "8", "--depth", "4", "--heads", "4"]
    return c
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
        if not line.strip(): continue
        u, pid, mem = [x.strip() for x in line.split(",")]
        if u != uuid or int(pid) in running: continue
        try:
            if os.stat(f"/proc/{pid}").st_uid == os.getuid(): continue
            age = float(subprocess.run(["ps", "-o", "etimes=", "-p", pid], capture_output=True, text=True).stdout.strip() or 0)
        except Exception: age = 1e9
        out.append((age, float(mem)))
    return out
json.dump({"node": a.node, "root": B, "jobs": kind, "n_jobs": len(jobs), "grid": {"dit": {"hidden": [512, 256, 128, 64], "tokens": 8, "depth": 4, "heads": 4}, "mlp": {"hidden": [4096]}, "d_latent": DS, "seeds": SEEDS, "mode": "zeropad", "steps": STEPS, "eval_interval": EVAL, "precision": "fp32"}, "budget": a.budget, "max_gpus": a.max_gpus, "idle_polls": a.idle_polls, "launched": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f"{OUT}/manifest_{a.node}.json", "w"), indent=1)
pending = [j for j in jobs if not analyzed(j)]; done_jobs = [j for j in jobs if analyzed(j)]
log(f"controller start pid {os.getpid()} node {a.node} root {B} jobs={kind}: {len(jobs)} jobs, {len(done_jobs)} analyzed already, {len(pending)} pending, gpus {sorted(gpu_state())}")
running = {}; analyzing = {}; idle_polls = {}
class Adopted:
    def __init__(self, pid): self.pid = pid
    def poll(self):
        try: return 0 if open(f"/proc/{self.pid}/stat").read().rsplit(")", 1)[1].split()[0] == "Z" else None
        except FileNotFoundError: return 0
for line in subprocess.run(["pgrep", "-u", str(os.getuid()), "-a", "-f", f"^{sys.executable} -u {RUN} "], capture_output=True, text=True).stdout.splitlines():
    pid, _, cl = line.partition(" "); args = cl.split()
    if OUT not in args: continue
    val = lambda flag: args[args.index(flag) + 1] if flag in args else None
    for j in pending:
        if (val("--arch") or "mlp", val("--d_latent"), val("--seed"), val("--hidden")) == (j["arch"], str(j["d"]), str(j["s"]), str(j["h"])):
            try: gpu = int([e for e in open(f"/proc/{pid}/environ", "rb").read().split(b"\0") if e.startswith(b"CUDA_VISIBLE_DEVICES=")][0].split(b"=")[1])
            except Exception: gpu = -1
            running[int(pid)] = (j, gpu, time.time(), Adopted(int(pid))); pending.remove(j); log(f"adopt gpu{gpu} pid {pid} {name(j)} (w {j['w']})"); break
def launch(j, gpu):
    lp = f"{LOGS}/pd2_{name(j)}.txt"; p = subprocess.Popen(cmd(j), stdout=open(lp, "a"), stderr=subprocess.STDOUT, env=dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu)), cwd=B, start_new_session=True)
    running[p.pid] = (j, gpu, time.time(), p); log(f"launch gpu{gpu} pid {p.pid} {j['arch']} h{j['h']} d{j['d']} s{j['s']} (w {j['w']})")
def start_analysis(j):
    steps = [str(s) for s in range(EVAL, STEPS + 1, EVAL)]
    p = subprocess.Popen([sys.executable, "-u", ANA, "--runs", rundir(j), "--steps", *steps, "--t_list", "0.1", "--out", f"{AN}/{name(j)}", "--threads", "4"], stdout=open(f"{LOGS}/pd2_analyze_{name(j)}.txt", "a"), stderr=subprocess.STDOUT, env=dict(ENV, OMP_NUM_THREADS="4"), cwd=B, start_new_session=True)
    analyzing[p.pid] = (j, time.time(), p); log(f"analyze start pid {p.pid} {name(j)}")
to_analyze = [j for j in pending if finished(j)]
for j in to_analyze: pending.remove(j)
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
                log(f"pruned {n} intermediate checkpoints of {name(j)}"); done_jobs.append(j)
            else: log(f"analysis FAILED for {name(j)}; checkpoints kept for a manual rerun")
    while to_analyze and len(analyzing) < 2: start_analysis(to_analyze.pop(0))
    if pending:
        g = gpu_state()
        for i in sorted(g):
            mine = [v for v in running.values() if v[1] == i]; load = sum(v[0]["w"] for v in mine)
            if not mine:
                if len({v[1] for v in running.values()}) >= a.max_gpus: continue
                o = others(g[i]["uuid"]); recent = any(age < 900 and mem >= 2048 for age, mem in o); big = any(mem >= 8192 for _, mem in o)
                idle_polls[i] = idle_polls.get(i, 0) + 1 if (g[i]["util"] < 15 and not recent) else 0
                if idle_polls[i] < (3 * a.idle_polls if big else a.idle_polls): continue
                log(f"gate open gpu{i}: util < 15% for {idle_polls[i]} polls, {len(o)} other process(es) holding {sum(m for _, m in o):.0f} MiB, none >= 2 GB younger than 15 min")
            while pending and load + pending[0]["w"] <= a.budget and g[i]["free_gb"] >= 10:
                j = pending.pop(0); launch(j, i); load += j["w"]; g[i]["free_gb"] -= 3
    time.sleep(60)
rows = []; header = None
for j in jobs:
    p = f"{AN}/{name(j)}.csv"
    if os.path.exists(p):
        r = list(csv.DictReader(open(p))); rows += r; header = header or (list(r[0].keys()) if r else None)
if header:
    with open(f"{AN}_all_{a.node}.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=header); w.writeheader(); w.writerows(rows)
log(f"ALL DONE node {a.node}: {sum(analyzed(j) for j in jobs)}/{len(jobs)} analyzed, {len(rows)} rows -> {AN}_all_{a.node}.csv"); open(f"{OUT}/DONE_{a.node}", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
