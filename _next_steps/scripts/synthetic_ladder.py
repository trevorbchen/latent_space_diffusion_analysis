"""PD3 removal ladder from the PD2 DiT-lite to the paper's MLP, one component removed per rung, cumulative, width H = hidden (LADDER_PREREG.md).
Order chosen so that no rung trains without the stabilisers it still needs (normalisation goes last, after the residual stream is gone); tokens go
before attention because attention over 8 tokens that cannot exchange information is not a usable model, while attention over one token is a linear path.
rung  model after the removal                                                          removed at this rung
 S0   PD2 DiT-lite: 8 tokens, attention, adaLN-Zero, ratio-4 blocks, pre-LN residual   (nothing; PD2 h256 cells)
 R1   same, default init for the modulation layers and the head                        zero initialisation
 R2   pre-LN transformer, time embedding added once to every token                     adaLN modulation (shift/scale/gate, final shift/scale)
 R3a  one token (whole vector in it), attention block kept: on one token it is a linear path  tokens (the d/8 per-token split)
 R3   one token, no attention: pre-LN residual MLP of ratio-4 blocks, time added once   attention block
 R4   blocks h <- h + GELU(W LN(h)) (the paper's block width, exact GELU)               ratio-4 two-layer block
 R5   time features concatenated to the input; linear read-in (E20 res_ln, depth 4)    time embedder added to the stream
 R6   h <- GELU(W LN(h)); out = W_out LN(h) (E20 ln shape)                              residual connection
 R7   h <- GELU(W h); linear read-in                                                    LayerNorm
 R8   paper MLP with 4 hidden layers                                                    linear read-in
 L0   paper MLP (3 hidden layers)                                                       (PD1 h256 cells)
Constructor signature matches E.MLPScore (d_latent, hidden, n_freq) so synthetic_variant_run.py / synthetic_variant_analyze.py can build it."""
S0 = dict(tokens=8, attn=True, adaln=True, zero=True, tadd=False, concat=False, ratio=4, res=True, ln=True, readin=True)
RUNGS = {"S0": S0}
RUNGS["R1"] = dict(S0, zero=False)
RUNGS["R2"] = dict(RUNGS["R1"], adaln=False, tadd=True)
RUNGS["R3a"] = dict(RUNGS["R2"], tokens=1)
RUNGS["R3"] = dict(RUNGS["R3a"], attn=False)
RUNGS["R4"] = dict(RUNGS["R3"], ratio=1)
RUNGS["R5"] = dict(RUNGS["R4"], concat=True, tadd=False)
RUNGS["R6"] = dict(RUNGS["R5"], res=False)
RUNGS["R7"] = dict(RUNGS["R6"], ln=False)
RUNGS["R8"] = dict(RUNGS["R7"], readin=False)
# One-seed causal screen. Historical rungs retain their original definitions.
RUNGS["F0"] = dict(RUNGS["R4"], gelu_approx="tanh")
RUNGS["F1"] = dict(RUNGS["R3"], ratio=1, two_linear=True)
RUNGS["F2"] = dict(RUNGS["R3"], freeze_output_projection=True)
def make_ladder_class(E, torch, rung, depth=4, heads=4):
    import torch.nn as nn, math
    F = RUNGS[rung]; T, ATTN, ADALN, ZERO, TADD, CONCAT, RATIO, RES, LN, READIN = (F[k] for k in ("tokens", "attn", "adaln", "zero", "tadd", "concat", "ratio", "res", "ln", "readin"))
    assert not (CONCAT and (ATTN or ADALN or TADD or T != 1)); assert READIN or (CONCAT and not RES and not LN and RATIO == 1)
    class Ladder(nn.Module):
        def __init__(self, d_latent, hidden=256, n_freq=32):
            super().__init__(); H = hidden; self.H, self.d, self.T, self.C = H, d_latent, T, d_latent // T; assert d_latent % T == 0
            self.register_buffer('freqs', torch.exp(torch.linspace(0, math.log(1000), n_freq)))
            if not READIN:   # paper MLP with 4 hidden layers
                self.net = nn.Sequential(nn.Linear(d_latent + 2 * n_freq, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, H), nn.GELU(), nn.Linear(H, d_latent)); return
            self.x_embed = nn.Linear(self.C + (2 * n_freq if CONCAT else 0), H)
            if not CONCAT: self.t_embed = nn.Sequential(nn.Linear(2 * n_freq, H), nn.SiLU(), nn.Linear(H, H)); self.pos = nn.Parameter(torch.randn(1, T, H) * 0.02)
            mk_ln = lambda: nn.LayerNorm(H, elementwise_affine=False, eps=1e-6) if LN else nn.Identity()
            def mk_mlp():
                two_linear = F.get("two_linear", RATIO == 4)
                approximation = F.get("gelu_approx", "tanh" if two_linear else "none")
                if not two_linear:
                    return nn.Sequential(nn.Linear(H, H), nn.GELU(approximate=approximation))
                inner = RATIO * H
                block = nn.Sequential(nn.Linear(H, inner), nn.GELU(approximate=approximation), nn.Linear(inner, H))
                if F.get("freeze_output_projection", False):
                    # Preserve R3's initial function and expanded features while
                    # testing whether the output projection must be learned.
                    block[-1].requires_grad_(False)
                return block
            self.blocks = nn.ModuleList(); self.ada = nn.ModuleList()
            for _ in range(depth):
                b = dict(ln2=mk_ln(), mlp=mk_mlp())
                if ATTN: b.update(ln1=mk_ln(), attn=nn.MultiheadAttention(H, heads, batch_first=True))
                self.blocks.append(nn.ModuleDict(b))
                if ADALN:
                    m = nn.Sequential(nn.SiLU(), nn.Linear(H, (6 if ATTN else 3) * H))
                    if ZERO: nn.init.zeros_(m[1].weight); nn.init.zeros_(m[1].bias)
                    self.ada.append(m)
            if ADALN:
                self.ada_final = nn.Sequential(nn.SiLU(), nn.Linear(H, 2 * H))
                if ZERO: nn.init.zeros_(self.ada_final[1].weight); nn.init.zeros_(self.ada_final[1].bias)
            self.ln_final = mk_ln(); self.out = nn.Linear(H, self.C)
            if ZERO: nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        def forward(self, x_t, t):
            if isinstance(t, (int, float)): t = torch.full((x_t.shape[0],), float(t), device=x_t.device)
            if t.dim() == 0: t = t.expand(x_t.shape[0])
            emb = torch.cat([torch.sin(t.unsqueeze(-1) * self.freqs), torch.cos(t.unsqueeze(-1) * self.freqs)], dim=-1); B = x_t.shape[0]
            if not READIN: return self.net(torch.cat([x_t, emb], dim=-1))
            if CONCAT: h = self.x_embed(torch.cat([x_t, emb], dim=-1)).unsqueeze(1); c = None
            else:
                c = self.t_embed(emb); h = self.x_embed(x_t.view(B, self.T, self.C)) + self.pos
                if TADD: h = h + c.unsqueeze(1)
            for i, blk in enumerate(self.blocks):
                if ADALN:
                    mods = self.ada[i](c).unsqueeze(1).chunk(6 if ATTN else 3, dim=-1)
                    if ATTN:
                        s1, b1, g1, s2, b2, g2 = mods; u = blk['ln1'](h) * (1 + s1) + b1; h = h + g1 * blk['attn'](u, u, u, need_weights=False)[0]
                    else: s2, b2, g2 = mods
                    u = blk['ln2'](h) * (1 + s2) + b2; h = h + g2 * blk['mlp'](u)
                else:
                    if ATTN: u = blk['ln1'](h); h = h + blk['attn'](u, u, u, need_weights=False)[0]
                    u = blk['mlp'](blk['ln2'](h)); h = h + u if RES else u
            hn = self.ln_final(h)
            if ADALN: sf, bf = self.ada_final(c).unsqueeze(1).chunk(2, dim=-1); hn = hn * (1 + sf) + bf
            return self.out(hn).reshape(B, -1)
    Ladder.__name__ = f"Ladder{rung}"; return Ladder
