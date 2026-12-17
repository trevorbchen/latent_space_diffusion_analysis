"""Shared data constructions for the rebuttal controls (E7 gain, E8 tile/zeropad, E9 d_int=10). Import-only module."""
import numpy as np, torch
def tile_generate_data(base_generate_data, n, d_intrinsic, d_latent, k, sigma_noise, scale, seed, sigma_signal):
    """Repeat the d_int-dimensional GMM signal m = d_latent/d_intrinsic times (no null noise), then rotate. Per-coordinate clean energy equals the d_int case."""
    assert d_latent % d_intrinsic == 0; m = d_latent // d_intrinsic
    data5, labels, means5, Q5 = base_generate_data(n, d_intrinsic, d_intrinsic, k, sigma_noise, scale, seed, sigma_signal=sigma_signal)
    d5o = (data5 @ Q5).numpy(); m5o = (means5 @ Q5).numpy()            # un-rotate (data = data_orig @ Q.T)
    do = np.tile(d5o, (1, m)); mo = np.tile(m5o, (1, m))
    rng = np.random.default_rng(seed + 12345); Q, _ = np.linalg.qr(rng.standard_normal((d_latent, d_latent)))
    return (torch.tensor(do @ Q.T, dtype=torch.float32), labels, torch.tensor(mo @ Q.T, dtype=torch.float32), torch.tensor(Q, dtype=torch.float32))
def tile_generate_test_samples(means, k, d_intrinsic, d_latent, Q, sigma_noise=0.0, n=2048, seed=None, sigma_signal=1.0):
    m = d_latent // d_intrinsic; rng = np.random.default_rng(seed); labels = rng.integers(0, k, size=n)
    mo = (means @ Q).numpy()[:, :d_intrinsic]; d5 = mo[labels] + rng.standard_normal((n, d_intrinsic)) * sigma_signal
    return torch.tensor(np.tile(d5, (1, m)) @ Q.T.numpy(), dtype=torch.float32)
def sigma0_orig(mode, D, d, sigma_signal, sigma_noise):
    """Clean per-component covariance in un-rotated coordinates."""
    if mode in ("noise", "gain"): return np.diag(np.r_[np.full(D, sigma_signal**2), np.full(d - D, sigma_noise**2)])
    if mode == "zeropad":         return np.diag(np.r_[np.full(D, sigma_signal**2), np.zeros(d - D)])
    if mode == "tile":
        m = d // D; T = np.tile(np.eye(D), (m, 1)); return sigma_signal**2 * (T @ T.T)
    raise ValueError(mode)
def signal_project(mode, v_o, D):
    """Projection of un-rotated vectors onto the signal subspace, expressed in D coordinates (scale-free use only)."""
    if mode == "tile": return v_o.reshape(v_o.shape[0], -1, D).mean(1)
    return v_o[:, :D]

def make_noiseinput_model(E, torch, d_latent, n_extra, hidden=256, n_freq=32, seed_gen=None):
    """MLPScore with n_extra additional input channels; forward appends fresh N(0, Delta_t) noise to x_t (train, eval, sampling)."""
    import torch.nn as nn, math
    model = E.MLPScore(d_latent, hidden, n_freq); model.net[0] = nn.Linear(d_latent + n_extra + 2 * n_freq, hidden)
    _fwd = E.MLPScore.forward
    def forward(x_t, t):
        if isinstance(t, (int, float)): t = torch.full((x_t.shape[0],), float(t), device=x_t.device)
        if t.dim() == 0: t = t.expand(x_t.shape[0])
        delta = (1 - torch.exp(-2 * t)).sqrt().unsqueeze(-1)
        z = torch.randn(x_t.shape[0], n_extra, generator=seed_gen) if seed_gen is not None else torch.randn(x_t.shape[0], n_extra, device=x_t.device)
        return _fwd(model, torch.cat([x_t, z * delta], -1), t)
    return model, forward

def make_extraout_model(E, torch, d_latent, n_extra, hidden=256, n_freq=32):
    """MLPScore whose last layer has d_latent + n_extra outputs; forward returns the first d_latent, full_forward returns all."""
    import torch.nn as nn
    model = E.MLPScore(d_latent, hidden, n_freq); model.net[-1] = nn.Linear(hidden, d_latent + n_extra)
    _fwd = E.MLPScore.forward
    def full_forward(x_t, t): return _fwd(model, x_t, t)
    def forward(x_t, t): return _fwd(model, x_t, t)[:, :d_latent]
    return model, forward, full_forward
def null_bypass(torch, Q, D, t, x_t):
    """Exact population score of zero-variance null coordinates: -x_null/Delta_t in the un-rotated frame, zero on the signal coordinates."""
    if isinstance(t, (int, float)): t = torch.full((x_t.shape[0],), float(t), device=x_t.device)
    if t.dim() == 0: t = t.expand(x_t.shape[0])
    delta = (1 - torch.exp(-2 * t)).unsqueeze(-1); x_o = x_t @ Q; s_o = -x_o / delta; s_o = s_o.clone(); s_o[:, :D] = 0
    return s_o @ Q.T

def make_variant_class(E, torch, branch=None, precond=None, sigma_d=1.0):
    """Subclass of E.MLPScore with an optional time-modulated linear branch (adaLN-lite) and optional EDM-style preconditioning."""
    import torch.nn as nn, math
    class VariantMLP(E.MLPScore):
        def __init__(self, d_latent, hidden=256, n_freq=32):
            super().__init__(d_latent, hidden, n_freq); self._d = d_latent
            if branch == "tlin":
                self.lin1 = nn.Linear(d_latent, d_latent, bias=False); self.gate = nn.Linear(2 * n_freq, d_latent); self.lin2 = nn.Linear(d_latent, d_latent, bias=False)
                nn.init.zeros_(self.lin2.weight)
        def forward(self, x_t, t):
            if isinstance(t, (int, float)): t = torch.full((x_t.shape[0],), float(t), device=x_t.device)
            if t.dim() == 0: t = t.expand(x_t.shape[0])
            emb = torch.cat([torch.sin(t.unsqueeze(-1) * self.freqs), torch.cos(t.unsqueeze(-1) * self.freqs)], dim=-1)
            delta = (1 - torch.exp(-2 * t)).unsqueeze(-1); et = torch.exp(t).unsqueeze(-1)
            if precond == "edm":
                y = x_t * et; sigma = delta.sqrt() * et; den = (sigma ** 2 + sigma_d ** 2).sqrt()
                c_in = 1.0 / den; c_skip = sigma_d ** 2 / den ** 2; c_out = sigma * sigma_d / den
                F = self.net(torch.cat([c_in * y, emb], dim=-1)); D = c_skip * y + c_out * F
                out = (D / et - x_t) / delta
            else:
                out = self.net(torch.cat([x_t, emb], dim=-1))
            if branch == "tlin": out = out + self.lin2(self.gate(emb) * self.lin1(x_t))
            return out
    return VariantMLP

def make_dit_class(E, torch, tokens=8, depth=4, heads=4, cond="adaln"):
    """DiT-lite score network on a vector latent: the d_latent coordinates are reshaped into `tokens` tokens of C = d_latent/tokens channels
    (the analogue of the pilot's 4x4xC grid: adding channels adds coordinates to EVERY token). Follows Peebles & Xie (2023): linear patch
    embedding, learned positional embedding, adaLN-Zero blocks (LN without affine -> shift/scale -> attention or 4x GELU MLP -> zero-init gate
    -> residual), final layer = adaLN (shift/scale) -> zero-init linear to C channels. Time conditioning = the MLP's 64 Fourier features ->
    SiLU MLP, as DiT's TimestepEmbedder. Outputs the score in the same parameterisation as the MLP (no preconditioning).
    Constructor signature matches E.MLPScore so run_experiment/analyzer can build it: hidden = transformer width H.
    cond='adaln' (E16) or 'additive' (E18 ablation): the time embedding c is ADDED to every token after the patch embedding, and the per-block
    shift/scale/gate vectors and the final shift/scale are time-independent learned parameters with the same zero initialisation. Everything
    else (tokens, width, depth, attention, MLP, init, head) is unchanged, so the only difference is whether time enters multiplicatively."""
    import torch.nn as nn, math
    class Const(nn.Module):
        def __init__(self, n): super().__init__(); self.v = nn.Parameter(torch.zeros(n))
        def forward(self, c): return self.v.unsqueeze(0).expand(c.shape[0], -1)
    class DiTLite(nn.Module):
        def __init__(self, d_latent, hidden=128, n_freq=32):
            super().__init__(); assert d_latent % tokens == 0, (d_latent, tokens)
            self.T, self.C, self.H, self.depth = tokens, d_latent // tokens, hidden, depth; H = hidden
            self.register_buffer('freqs', torch.exp(torch.linspace(0, math.log(1000), n_freq)))
            self.x_embed = nn.Linear(self.C, H); self.pos = nn.Parameter(torch.randn(1, self.T, H) * 0.02)
            self.t_embed = nn.Sequential(nn.Linear(2 * n_freq, H), nn.SiLU(), nn.Linear(H, H))
            self.blocks = nn.ModuleList(); self.ada = nn.ModuleList()
            for _ in range(depth):
                self.blocks.append(nn.ModuleDict(dict(ln1=nn.LayerNorm(H, elementwise_affine=False, eps=1e-6), attn=nn.MultiheadAttention(H, heads, batch_first=True),
                                                      ln2=nn.LayerNorm(H, elementwise_affine=False, eps=1e-6), mlp=nn.Sequential(nn.Linear(H, 4 * H), nn.GELU(approximate='tanh'), nn.Linear(4 * H, H)))))
                if cond == "adaln": m = nn.Sequential(nn.SiLU(), nn.Linear(H, 6 * H)); nn.init.zeros_(m[1].weight); nn.init.zeros_(m[1].bias)
                else: m = Const(6 * H)
                self.ada.append(m)
            if cond == "adaln": self.ada_final = nn.Sequential(nn.SiLU(), nn.Linear(H, 2 * H)); nn.init.zeros_(self.ada_final[1].weight); nn.init.zeros_(self.ada_final[1].bias)
            else: self.ada_final = Const(2 * H)
            self.ln_final = nn.LayerNorm(H, elementwise_affine=False, eps=1e-6); self.out = nn.Linear(H, self.C); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        def forward(self, x_t, t):
            if isinstance(t, (int, float)): t = torch.full((x_t.shape[0],), float(t), device=x_t.device)
            if t.dim() == 0: t = t.expand(x_t.shape[0])
            emb = torch.cat([torch.sin(t.unsqueeze(-1) * self.freqs), torch.cos(t.unsqueeze(-1) * self.freqs)], dim=-1)
            c = self.t_embed(emb); B = x_t.shape[0]; h = self.x_embed(x_t.view(B, self.T, self.C)) + self.pos
            if cond == "additive": h = h + c.unsqueeze(1)
            for blk, ada in zip(self.blocks, self.ada):
                s1, b1, g1, s2, b2, g2 = ada(c).unsqueeze(1).chunk(6, dim=-1)
                u = blk['ln1'](h) * (1 + s1) + b1; h = h + g1 * blk['attn'](u, u, u, need_weights=False)[0]
                u = blk['ln2'](h) * (1 + s2) + b2; h = h + g2 * blk['mlp'](u)
            sf, bf = self.ada_final(c).unsqueeze(1).chunk(2, dim=-1)
            return self.out(self.ln_final(h) * (1 + sf) + bf).reshape(B, -1)
    return DiTLite

def make_resmlp_class(E, torch, residual=True, ln=True):
    """E20: the paper's MLPScore with a residual stream and/or non-affine LayerNorm, nothing else changed. Time features are concatenated to the
    input exactly as in MLPScore. h0 = W_in [x_t, emb] (a linear read-in: the residual stream); three blocks h <- h + GELU(W_i LN(h)) when residual
    (h <- GELU(W_i LN(h)) when not); head W_out LN(h). LN is DiT's non-affine LayerNorm, or the identity when ln=False. Standard init, no gating.
    Width 256 as in the paper; 0.23M params at d = 40 (the plain MLP has 0.17M: one more hidden Linear). Constructor matches E.MLPScore."""
    import torch.nn as nn, math
    class ResMLP(nn.Module):
        def __init__(self, d_latent, hidden=256, n_freq=32):
            super().__init__(); self.register_buffer('freqs', torch.exp(torch.linspace(0, math.log(1000), n_freq)))
            self.inp = nn.Linear(d_latent + 2 * n_freq, hidden); self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(3)])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6) if ln else nn.Identity() for _ in range(4)])
            self.out = nn.Linear(hidden, d_latent); self.act = nn.GELU()
        def forward(self, x_t, t):
            if isinstance(t, (int, float)): t = torch.full((x_t.shape[0],), float(t), device=x_t.device)
            if t.dim() == 0: t = t.expand(x_t.shape[0])
            emb = torch.cat([torch.sin(t.unsqueeze(-1) * self.freqs), torch.cos(t.unsqueeze(-1) * self.freqs)], dim=-1)
            h = self.inp(torch.cat([x_t, emb], dim=-1))
            for lin, nrm in zip(self.layers, self.norms[:3]):
                u = self.act(lin(nrm(h))); h = h + u if residual else u
            return self.out(self.norms[3](h))
    return ResMLP
