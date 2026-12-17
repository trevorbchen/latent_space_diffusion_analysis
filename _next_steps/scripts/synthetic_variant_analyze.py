"""Analysis for E2 baselines and the rebuttal controls (E7/E8/E9). For each run dir (data.npz + samples/ + metrics.jsonl):
  mem_full, mem_sig  : NN-ratio memorized fraction (Bonnaire form, <1/3) in the full space and after projection onto the signal subspace
  alpha(t)           : <s_theta - s*, s_emp - s*> / ||s_emp - s*||^2 in the signal subspace on 4096 held-out points (seed 9999, noise seed 123)
  corrected error    : population score error per coordinate at t=0.1 recovered from the logged test_loss via the DSM identity (C computed here)
Usage: python3 synthetic_variant_analyze.py --runs 'glob' [--runs 'glob2'] --steps 50000 250000 500000 1000000 --t_list 0.1 --out prefix"""
import argparse, glob, json, os, re, sys, math, csv, numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))); sys.path.insert(0, os.path.dirname(__file__))
import experiment_v2 as E, synthetic_variants as V
ap = argparse.ArgumentParser(); ap.add_argument("--runs", action="append", required=True); ap.add_argument("--steps", type=int, nargs="*", default=None)
ap.add_argument("--t_list", type=float, nargs="*", default=[0.1]); ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--no_mem", action="store_true")
a = ap.parse_args(); torch.set_num_threads(a.threads)
def meta_for(run):
    if os.path.exists(run + "/meta.json"): return json.load(open(run + "/meta.json"))
    cfg = json.load(open(run + "/config.json"))
    if os.path.exists(run + "/gain.json"):
        return {"mode": "gain", "d_intrinsic": cfg["d_intrinsic"], "d_latent": cfg["d_latent"], "input_gain": json.load(open(run + "/gain.json"))["input_gain"], "sigma_noise": cfg["sigma_noise"], "sigma_signal": cfg["sigma_signal"], "scale": cfg["scale"], "k": cfg["k"]}
    return {"mode": "noise", "d_intrinsic": cfg["d_intrinsic"], "d_latent": cfg["d_latent"], "input_gain": 1.0, "sigma_noise": cfg["sigma_noise"], "sigma_signal": cfg["sigma_signal"], "scale": cfg["scale"], "k": cfg["k"]}
def pop_score_orig(x_o, means_o, Sig0, t):
    ent, dl = math.exp(-t), 1 - math.exp(-2 * t); S = ent**2 * Sig0 + dl * np.eye(Sig0.shape[0]); P = torch.tensor(np.linalg.inv(S), dtype=torch.float64)
    x = x_o.double(); mu = ent * means_o.double(); sh = x.unsqueeze(1) - mu.unsqueeze(0); shp = sh @ P; lw = -0.5 * (sh * shp).sum(-1); w = torch.softmax(lw - lw.max(1, keepdim=True).values, 1)
    return -(w.unsqueeze(-1) * shp).sum(1).float()
def emp_score_orig(x_o, tr_o, t):
    ent, dl = math.exp(-t), 1 - math.exp(-2 * t); m = ent * tr_o; d2 = torch.cdist(x_o, m) ** 2; w = torch.softmax(-d2 / (2 * dl), 1); return (w @ m - x_o) / dl
def frac(gen, train):
    d = torch.cdist(torch.as_tensor(gen, dtype=torch.float32), torch.as_tensor(train, dtype=torch.float32)); nn = torch.topk(d, 2, dim=1, largest=False).values
    r = nn[:, 0] / (nn[:, 1] + 1e-10); return float((r < 1 / 3).float().mean())
rows = []
for pat in a.runs:
  for run in sorted(glob.glob(pat)):
    if not os.path.exists(run + "/data.npz"): continue
    M = meta_for(run); mode, D, d, g = M["mode"], M["d_intrinsic"], M["d_latent"], float(M["input_gain"]); cfg = json.load(open(run + "/config.json")); seed = cfg["seed"]
    z = np.load(run + "/data.npz"); tr = torch.tensor(z["train"]); Q = torch.tensor(z["Q"]); means = torch.tensor(z["means"]); tr_o = tr @ Q; means_o = means @ Q
    Sig0 = V.sigma0_orig("noise" if mode in ("gain", "noiseinput", "extraout") else ("zeropad" if mode == "zeropad_bypass" else mode), D, d, M["sigma_signal"], M["sigma_noise"]); proj = lambda v: V.signal_project(mode, v, D)
    gen_test = V.tile_generate_test_samples if mode == "tile" else E.generate_test_samples
    test = gen_test(means, M["k"], D, d, Q, sigma_noise=M["sigma_noise"], n=4096, seed=9999, sigma_signal=M["sigma_signal"]); test_o = test @ Q
    # DSM constant C for the run's own fixed 2048-point test set (seed 9999) and its first torch draw after manual_seed(seed)
    t2048 = gen_test(means, M["k"], D, d, Q, sigma_noise=M["sigma_noise"], n=2048, seed=9999, sigma_signal=M["sigma_signal"]); torch.manual_seed(seed); eps = torch.randn_like(t2048)
    T0 = 0.1; ent0, dl0 = math.exp(-T0), 1 - math.exp(-2 * T0); xt0_o = (ent0 * t2048 + math.sqrt(dl0) * eps) @ Q
    C = float(((pop_score_orig(xt0_o, means_o, Sig0, T0) - (-(eps @ Q) / math.sqrt(dl0))) ** 2).sum(1).mean())
    logged = {}
    for l in open(run + "/metrics.jsonl"):
        j = json.loads(l); logged[int(j["step"])] = j
    ckpts = sorted(int(re.search(r"step(\d+)", f).group(1)) for f in glob.glob(run + "/samples/model_step*.pt")); steps = [s for s in (a.steps or ckpts) if s in ckpts]
    if mode == "noiseinput":
        ngen = torch.Generator().manual_seed(777); model, call = V.make_noiseinput_model(E, torch, d, int(M["n_extra"]), seed_gen=ngen)
    elif mode == "extraout":
        model, call, _ = V.make_extraout_model(E, torch, d, int(M["n_extra"]))
    elif M.get("trunk", "plain") != "plain":
        model = V.make_resmlp_class(E, torch, residual=M["trunk"] in ("res_ln", "res"), ln=M["trunk"] in ("res_ln", "ln"))(d, hidden=cfg["hidden"], n_freq=32); call = model
    elif M.get("arch", "mlp") == "ladder":
        import synthetic_ladder as LAD; model = LAD.make_ladder_class(E, torch, M["rung"], depth=int(M.get("depth", 4)))(d, hidden=cfg["hidden"], n_freq=32); call = model
    elif M.get("arch", "mlp") == "dit":
        model = V.make_dit_class(E, torch, tokens=int(M["tokens"]), depth=int(M["depth"]), heads=int(M["heads"]), cond=M.get("cond", "adaln"))(d, hidden=cfg["hidden"], n_freq=32); call = model
    elif M.get("branch", "none") != "none" or M.get("precond", "none") != "none":
        cls = V.make_variant_class(E, torch, branch=None if M.get("branch", "none") == "none" else M["branch"], precond=None if M.get("precond", "none") == "none" else M["precond"], sigma_d=float(M.get("sigma_d", 1.0)))
        model = cls(d, hidden=cfg["hidden"], n_freq=32); call = model
    else:
        model = E.MLPScore(d, hidden=cfg["hidden"], n_freq=32); call = model   # zeropad_bypass: the bypass only touches null coordinates, which the signal-projected readouts ignore
    for step in steps:
        model.load_state_dict(torch.load(f"{run}/samples/model_step{step:08d}.pt")); model.eval(); row = dict(mode=mode, d_int=D, d_lat=d, gain=g, seed=seed, step=step, run=run, hidden=cfg["hidden"], branch=M.get("branch","none"), precond=M.get("precond","none"), arch=M.get("arch","mlp"), cond=M.get("cond","adaln"), tokens=M.get("tokens", 8), trunk=M.get("trunk", "plain"), rung=M.get("rung"), sigma_noise=M["sigma_noise"])
        if step in logged: row["corrected_err_per_dim"] = logged[step]["test_loss"] / dl0 - C / d; row["logged_mem_full"] = logged[step]["memorization_fraction"]
        for t in a.t_list:
            ent, dl = math.exp(-t), 1 - math.exp(-2 * t); gen = torch.Generator().manual_seed(123); x_t = ent * test + math.sqrt(dl) * torch.randn(test.shape, generator=gen)
            with torch.no_grad(): s_th = call(x_t * g, torch.full((len(x_t),), t))
            x_t_o = x_t @ Q; st = pop_score_orig(x_t_o, means_o, Sig0, t); se = emp_score_orig(x_t_o, tr_o, t); sp = s_th @ Q
            A = proj(sp - st); B = proj(se - st); row[f"alpha_t{t:g}"] = float((A * B).sum() / (B * B).sum()); row[f"gap_sig_t{t:g}"] = float((B * B).sum(1).mean()); row[f"err_sig_t{t:g}"] = float((A * A).sum(1).mean())
        if not a.no_mem:
            gf = f"{run}/samples/gen_step{step:08d}.npy"
            if os.path.exists(gf): gen_o = torch.tensor(np.load(gf)) @ Q; row["mem_full"] = frac(gen_o, tr_o); row["mem_sig"] = frac(proj(gen_o), proj(tr_o))
        rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "run"}, flush=True)
if rows:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("mode", "d_int", "d_lat", "gain", "seed", "step"), k))
    with open(a.out + ".csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", a.out + ".csv", len(rows), "rows")
