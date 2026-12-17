"""General runner for the rebuttal controls. experiment_v2.py is imported UNMODIFIED; hooks only change the data construction
(--mode noise|zeropad|tile), the input gain (--gain) and d_intrinsic. Saves data, samples and checkpoints every 50k steps.
  python3 _next_steps/scripts/synthetic_variant_run.py --mode tile --d_latent 40 --seed 42 --total_steps 1000000
  python3 _next_steps/scripts/synthetic_variant_run.py --mode noise --d_intrinsic 10 --d_latent 40 --seed 42 --total_steps 1500000
"""
import argparse, sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))); sys.path.insert(0, os.path.dirname(__file__))
torch.set_num_threads(1)
import experiment_v2 as E, synthetic_variants as V
ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["noise", "zeropad", "tile", "noiseinput", "extraout", "zeropad_bypass"], default="noise"); ap.add_argument("--n_extra", type=int, default=0); ap.add_argument("--d_intrinsic", type=int, default=5)
ap.add_argument("--d_latent", type=int, required=True); ap.add_argument("--gain", type=float, default=1.0); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--total_steps", type=int, default=1_000_000); ap.add_argument("--out_root", required=True)
ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--branch", choices=["none", "tlin"], default="none"); ap.add_argument("--precond", choices=["none", "edm"], default="none")
ap.add_argument("--arch", choices=["mlp", "dit", "ladder"], default="mlp"); ap.add_argument("--rung", default=None); ap.add_argument("--tokens", type=int, default=8); ap.add_argument("--depth", type=int, default=4); ap.add_argument("--heads", type=int, default=4); ap.add_argument("--cond", choices=["adaln", "additive"], default="adaln"); ap.add_argument("--trunk", choices=["plain", "res_ln", "res", "ln"], default="plain")
ap.add_argument("--sigma_noise", type=float, default=None); ap.add_argument("--device", default="cpu"); ap.add_argument("--eval_interval", type=int, default=50_000); a = ap.parse_args()
sig_noise = (0.5 if a.mode in ("noise", "noiseinput", "extraout") else 0.0) if a.sigma_noise is None else a.sigma_noise
suffix = (f"_x{a.n_extra}" if a.mode in ("noiseinput", "extraout") else "") + (f"_h{a.hidden}" if a.hidden != 256 else "") + (f"_b{a.branch}" if a.branch != "none" else "") + (f"_p{a.precond}" if a.precond != "none" else "") + (f"_adit_T{a.tokens}_L{a.depth}" + ("_add" if a.cond == "additive" else "") if a.arch == "dit" else "") + (f"_sn{a.sigma_noise:g}" if a.sigma_noise is not None else "") + (f"_tk{a.trunk}" if a.trunk != "plain" else "") + (f"_lad{a.rung}" if a.arch == "ladder" else "")
out = os.path.join(a.out_root, f"{a.mode}_di{a.d_intrinsic}_d{a.d_latent}_g{a.gain:g}_n500_s{a.seed}" + suffix)
import math as _m; sigma_d = _m.sqrt((3.0**2 + a.d_intrinsic * 1.0**2 + (a.d_latent - a.d_intrinsic) * (sig_noise**2)) / a.d_latent); os.makedirs(os.path.join(out, "samples"), exist_ok=True)
json.dump({"mode": a.mode, "n_extra": a.n_extra, "hidden": a.hidden, "branch": a.branch, "precond": a.precond, "sigma_d": sigma_d, "arch": a.arch, "tokens": a.tokens, "depth": a.depth, "heads": a.heads, "cond": a.cond, "trunk": a.trunk, "rung": a.rung, "device": a.device, "d_intrinsic": a.d_intrinsic, "d_latent": a.d_latent, "input_gain": a.gain, "sigma_noise": sig_noise, "sigma_signal": 1.0, "scale": 3.0, "k": 10}, open(os.path.join(out, "meta.json"), "w"))
EVAL = a.eval_interval
cfg = E.Config(d_intrinsic=a.d_intrinsic, d_latent=a.d_latent, k=10, sigma_noise=sig_noise, sigma_signal=1.0, scale=3.0, n=500, hidden=a.hidden, n_freq=32,
               lr=1e-4, batch_size=256, total_steps=a.total_steps, t_min=0.01, t_max=3.0, eval_interval=EVAL, n_gen_samples=5000, n_sde_steps=500, t_eval=0.1, seed=a.seed, results_dir=out)
if a.gain != 1.0:
    G = float(a.gain); _fwd = E.MLPScore.forward
    def forward(self, x_t, t): return _fwd(self, x_t * G, t)
    E.MLPScore.forward = forward
_gd = E.generate_data
def generate_data(n, d_intrinsic, d_latent, k=10, sigma_noise=10.0, scale=100.0, seed=42, sigma_signal=30.0):
    res = V.tile_generate_data(_gd, n, d_intrinsic, d_latent, k, sigma_noise, scale, seed, sigma_signal) if a.mode == "tile" else _gd(n, d_intrinsic, d_latent, k, sigma_noise, scale, seed, sigma_signal=sigma_signal)
    data, labels, means, Q = res[:4]; to = lambda x: x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    np.savez(os.path.join(out, "data.npz"), train=to(data), labels=to(labels), means=to(means), Q=to(Q))
    if a.mode == "zeropad_bypass": _Q["Q"] = Q.float()
    return res
E.generate_data = generate_data
if a.mode == "tile": E.generate_test_samples = V.tile_generate_test_samples
if a.mode == "noiseinput":
    import torch.nn as nn
    NX = a.n_extra; _init = E.MLPScore.__init__; _fwd0 = E.MLPScore.forward
    def __init__(self, d_latent, hidden=256, n_freq=32):
        _init(self, d_latent, hidden, n_freq); self.net[0] = nn.Linear(d_latent + NX + 2 * n_freq, hidden)
    def forward(self, x_t, t):
        if isinstance(t, (int, float)): t = torch.full((x_t.shape[0],), float(t), device=x_t.device)
        if t.dim() == 0: t = t.expand(x_t.shape[0])
        delta = (1 - torch.exp(-2 * t)).sqrt().unsqueeze(-1)
        return _fwd0(self, torch.cat([x_t, torch.randn(x_t.shape[0], NX, device=x_t.device) * delta], -1), t)
    E.MLPScore.__init__ = __init__; E.MLPScore.forward = forward
if a.mode == "extraout":
    import torch.nn as nn, math
    NX = a.n_extra; _init = E.MLPScore.__init__; _fwd0 = E.MLPScore.forward
    def __init__(self, d_latent, hidden=256, n_freq=32):
        _init(self, d_latent, hidden, n_freq); self.net[-1] = nn.Linear(hidden, d_latent + NX); self._d = d_latent
    def forward(self, x_t, t): return _fwd0(self, x_t, t)[:, :self._d]
    E.MLPScore.__init__ = __init__; E.MLPScore.forward = forward
    def train_step(model, data, optimizer, device, t_min=0.01, t_max=3.0):
        B = data.shape[0]; t = torch.rand(B, device=device) * (t_max - t_min) + t_min; delta_t = 1 - torch.exp(-2 * t); e_neg_t = torch.exp(-t)
        noise = torch.randn_like(data); x_t = e_neg_t.unsqueeze(-1) * data + delta_t.sqrt().unsqueeze(-1) * noise
        full = _fwd0(model, x_t, t); noise_extra = torch.randn(B, NX, device=device)
        residual = torch.cat([delta_t.sqrt().unsqueeze(-1) * full[:, :data.shape[1]] + noise, delta_t.sqrt().unsqueeze(-1) * full[:, data.shape[1]:] + noise_extra], -1)
        loss = (residual ** 2).sum(dim=-1).mean(); optimizer.zero_grad(); loss.backward(); E.opt_step(optimizer, device); return loss.item()
    E.train_step = train_step
if a.arch == "dit":
    assert a.branch == "none" and a.precond == "none" and a.mode in ("noise", "zeropad", "tile"), "dit arch only with plain data modes"
    E.MLPScore = V.make_dit_class(E, torch, tokens=a.tokens, depth=a.depth, heads=a.heads, cond=a.cond)
if a.arch == "ladder":
    assert a.rung and a.branch == "none" and a.precond == "none" and a.trunk == "plain" and a.mode == "zeropad", "ladder rungs only on plain zeropad"
    import synthetic_ladder as LAD; E.MLPScore = LAD.make_ladder_class(E, torch, a.rung, depth=a.depth)
if a.trunk != "plain":
    assert a.arch == "mlp" and a.branch == "none" and a.precond == "none", "trunk variants only on the plain MLP"
    E.MLPScore = V.make_resmlp_class(E, torch, residual=a.trunk in ("res_ln", "res"), ln=a.trunk in ("res_ln", "ln"))
if a.device != "cpu":
    _dev = torch.device(a.device); E.get_device = lambda: _dev
if a.branch != "none" or a.precond != "none":
    E.MLPScore = V.make_variant_class(E, torch, branch=None if a.branch == "none" else a.branch, precond=None if a.precond == "none" else a.precond, sigma_d=sigma_d)
if a.mode == "zeropad_bypass":
    _fwd0 = E.MLPScore.forward; _Q = {}
    def forward(self, x_t, t): return _fwd0(self, x_t, t) + V.null_bypass(torch, _Q["Q"], a.d_intrinsic, t, x_t)
    E.MLPScore.forward = forward
_gs = E.generate_samples; _k = {"i": 0}
def generate_samples(model, *args, **kw):
    x = _gs(model, *args, **kw); i = _k["i"]; _k["i"] += 1; step = 1 if i == 0 else i * EVAL
    if step > 1:
        np.save(os.path.join(out, "samples", f"gen_step{step:08d}.npy"), x.detach().cpu().numpy().astype(np.float32))
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(out, "samples", f"model_step{step:08d}.pt"))
    if a.device == "mps": torch.mps.empty_cache()
    return x
E.generate_samples = generate_samples
E.run_experiment(cfg)
