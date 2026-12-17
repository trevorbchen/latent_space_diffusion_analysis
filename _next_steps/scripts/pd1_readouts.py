"""PD1 pre-registered readouts (PHASE_DIAGRAM_PREREG.md): T1 collapse, T2 equal-load, T3 shrink-with-width, T4 onset order.
Input: the analyzer CSV (synthetic_variant_analyze.py; columns hidden, d_lat, seed, step, alpha_t0.1, mem_sig). Output: <out>.md and <out>_cells.csv.
  python3 pd1_readouts.py --csv pd1.csv --out _next_steps/pd1_runs/analysis/pd1_readouts
  python3 pd1_readouts.py --metrics-root _next_steps/pd1_runs/runs --out ...   (preview from logged in-training mem only; no alpha)"""
import argparse, csv, glob, json, math, os, random, statistics as st
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("--csv"); ap.add_argument("--metrics-root"); ap.add_argument("--out", required=True)
ap.add_argument("--final", type=int, default=1_000_000); ap.add_argument("--mem_thr", type=float, default=0.05); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
FINAL = a.final; rows = []
if a.csv:
    for r in csv.DictReader(open(a.csv)):
        rows.append(dict(h=int(r["hidden"]), d=int(r["d_lat"]), s=int(r["seed"]), step=int(r["step"]), alpha=float(r["alpha_t0.1"]) if r.get("alpha_t0.1") not in (None, "") else float("nan"), mem=float(r["mem_sig"]) if r.get("mem_sig") not in (None, "") else float("nan")))
else:
    for rd in sorted(glob.glob(os.path.join(a.metrics_root, "zeropad*"))):
        cfg = json.load(open(rd + "/config.json"))
        for l in open(rd + "/metrics.jsonl"):
            j = json.loads(l); rows.append(dict(h=cfg["hidden"], d=cfg["d_latent"], s=cfg["seed"], step=int(j["step"]), alpha=float("nan"), mem=float(j["memorization_fraction"])))
HS = sorted({r["h"] for r in rows}); DS = sorted({r["d"] for r in rows}); SEEDS = sorted({r["s"] for r in rows})
series = defaultdict(dict)   # (h,d,s) -> {step: (alpha, mem)}
for r in rows: series[(r["h"], r["d"], r["s"])][r["step"]] = (r["alpha"], r["mem"])
def final_val(h, d, s, k):
    v = series[(h, d, s)].get(FINAL); return (v[k] if v else float("nan"))
def tau(h, d, s):
    for step in sorted(series[(h, d, s)]):
        if step > 1 and series[(h, d, s)][step][1] >= a.mem_thr: return step
    return None   # censored at FINAL
def mean(xs): xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]; return st.mean(xs) if xs else float("nan")
def sd(xs): xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]; return st.pstdev(xs) if len(xs) > 1 else float("nan")
cells = {}
for h in HS:
    for d in DS:
        al = [final_val(h, d, s, 0) for s in SEEDS]; me = [final_val(h, d, s, 1) for s in SEEDS]; ta = [tau(h, d, s) for s in SEEDS]
        tc = [t if t is not None else FINAL for t in ta]; cens = sum(t is None for t in ta)
        cells[(h, d)] = dict(h=h, d=d, ratio=d / h, A=mean(al), A_sd=sd(al), M=mean(me), M_sd=sd(me), tau_med=st.median(tc), tau_cens=cens, n=len([x for x in me if not math.isnan(x)]), alphas=al, mems=me, taus=ta)
HAVE_ALPHA = any(not math.isnan(c["A"]) for c in cells.values())
# ---- isotonic (PAVA) fit and R2
def pava(y, w=None):
    n = len(y); w = w or [1.0] * n; out = []
    for b in [[y[i], w[i], 1] for i in range(n)]:
        out.append(b)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            b2 = out.pop(); b1 = out.pop(); W = b1[1] + b2[1]; out.append([(b1[0] * b1[1] + b2[0] * b2[1]) / W, W, b1[2] + b2[2]])
    fit = []
    for b in out: fit += [b[0]] * b[2]
    return fit
def iso_r2(x, y):
    # cells with identical x are pooled first (weighted PAVA), so the fit cannot depend on their input order
    g = {}
    for xi, yi in zip(x, y): g.setdefault(xi, []).append(yi)
    xs = sorted(g); ys = [st.mean(g[v]) for v in xs]; ws = [float(len(g[v])) for v in xs]; best = None
    for direction in ("increasing", "decreasing"):
        yy = ys if direction == "increasing" else [-v for v in ys]; fit = pava(yy, ws); fit = fit if direction == "increasing" else [-v for v in fit]
        pred = {xv: fv for xv, fv in zip(xs, fit)}; ybar = st.mean(y)
        ssr = sum((yi - pred[xi]) ** 2 for xi, yi in zip(x, y)); sst = sum((yi - ybar) ** 2 for yi in y); r2 = 1 - ssr / sst if sst > 0 else float("nan")
        if best is None or r2 > best[0]: best = (r2, direction)
    return best
def t1(key):
    pts = [(c, c[key]) for c in cells.values() if not math.isnan(c[key])]
    if len(pts) < 6: return None
    y = [v for _, v in pts]; res = {}
    for name, fx in (("log(d/h)", lambda c: math.log(c["ratio"])), ("log d", lambda c: math.log(c["d"])), ("log h", lambda c: math.log(c["h"]))):
        res[name] = iso_r2([fx(c) for c, _ in pts], y)
    r_ratio = res["log(d/h)"][0]; r_single = max(res["log d"][0], res["log h"][0])
    lab = "CAPACITY COLLAPSE" if (r_ratio >= 0.90 and r_ratio - r_single >= 0.10) else ("NO COLLAPSE" if (r_ratio < 0.70 or r_ratio <= r_single) else "PARTIAL")
    return dict(res=res, label=lab)
# ---- T2 equal-load pairs
def t2():
    if not HAVE_ALPHA: return None
    keys = [k for k in cells if not math.isnan(cells[k]["A"])]; pooled = math.sqrt(mean([cells[k]["A_sd"] ** 2 for k in keys if not math.isnan(cells[k]["A_sd"])]))
    pairs = []
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1:]:
            r1, r2 = cells[k1]["ratio"], cells[k2]["ratio"]
            if max(r1, r2) / min(r1, r2) <= 1.25: pairs.append((k1, k2, abs(cells[k1]["A"] - cells[k2]["A"])))
    ok = sum(p[2] <= pooled for p in pairs); frac = ok / len(pairs) if pairs else float("nan")
    return dict(pooled_sd=pooled, pairs=pairs, ok=ok, n=len(pairs), frac=frac, label=("PASSES" if frac >= 0.8 else "FAILS") if pairs else "NO PAIRS")
# ---- T3 shrink with width: D(h) = tau_med(h,160)/tau_med(h,8); G(h) = A(h,8) - A(h,160); bootstrap SD over seeds
def t3():
    dlo, dhi = min(DS), max(DS); rnd = random.Random(0); out = []
    for h in HS:
        c8, c160 = cells[(h, dlo)], cells[(h, dhi)]; D = None if (c8["tau_cens"] >= 2 or c160["tau_cens"] >= 2) else c160["tau_med"] / c8["tau_med"]
        G = c8["A"] - c160["A"] if HAVE_ALPHA else float("nan"); Gs, Ds = [], []
        for _ in range(a.boot):
            s8 = [rnd.choice(range(len(SEEDS))) for _ in SEEDS]; s160 = [rnd.choice(range(len(SEEDS))) for _ in SEEDS]
            if HAVE_ALPHA: Gs.append(mean([c8["alphas"][i] for i in s8]) - mean([c160["alphas"][i] for i in s160]))
            t8 = st.median([(c8["taus"][i] or FINAL) for i in s8]); t160 = st.median([(c160["taus"][i] or FINAL) for i in s160]); Ds.append(t160 / t8)
        out.append(dict(h=h, D=D, D_sd=sd(Ds), D_cens=(c8["tau_cens"], c160["tau_cens"]), G=G, G_sd=sd(Gs)))
    def verdict(vals, sds):
        seq = [(v, s) for v, s in zip(vals, sds) if v is not None and not math.isnan(v)]
        if len(seq) < 2: return "UNDETERMINED"
        inc = [(seq[i + 1][0] - seq[i][0], seq[i][1]) for i in range(len(seq) - 1)]
        if any(di > 0 and di > s for di, s in inc): return "DOES NOT SHRINK"
        if all(di <= 0 for di, _ in inc): return "SHRINKS"
        return "MIXED"
    vD = verdict([o["D"] for o in out], [o["D_sd"] for o in out]); vG = verdict([o["G"] for o in out], [o["G_sd"] for o in out]) if HAVE_ALPHA else "n/a"
    comp = [v for v in (vD, vG) if v not in ("UNDETERMINED", "n/a")]   # a readout censored everywhere (no uncensored range) cannot vote
    lab = "UNDETERMINED" if not comp else ("DOES NOT SHRINK" if "DOES NOT SHRINK" in comp else ("SHRINKS" if all(v == "SHRINKS" for v in comp) else "MIXED"))
    return dict(rows=out, vD=vD, vG=vG, label=lab)
# ---- T4 onset order within each width
def t4():
    per_h = {}
    for h in HS:
        ok_seeds = 0
        for si, s in enumerate(SEEDS):
            ts = [cells[(h, d)]["taus"][si] if cells[(h, d)]["taus"][si] is not None else float("inf") for d in DS]
            if all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1)): ok_seeds += 1
        per_h[h] = ok_seeds
    passing = sum(v == len(SEEDS) for v in per_h.values()); failing = len(HS) - passing
    lab = "DELAY HOLDS AT EVERY WIDTH" if passing >= 5 else ("DELAY IS WIDTH-LIMITED" if failing >= 2 else "PARTIAL")
    return dict(per_h=per_h, passing=passing, label=lab)
T1A = t1("A") if HAVE_ALPHA else None; T1M = t1("M"); T2 = t2(); T3 = t3(); T4 = t4()
def f(x, p=3): return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"
def ft(c): return (f"{c['tau_med']/1e3:.0f}k" + (f" c{c['tau_cens']}" if c["tau_cens"] else "")) if c["tau_cens"] < 2 else f">{FINAL/1e3:.0f}k c{c['tau_cens']}"
L = []; L.append(f"# PD1 readouts ({'analyzer CSV: ' + a.csv if a.csv else 'PREVIEW from logged in-training memorization only (full space, no alpha): ' + a.metrics_root})")
L.append(f"Grid: h {HS}; d {DS}; seeds {SEEDS}; final step {FINAL}; memorization threshold {a.mem_thr}; cells {len(cells)}.\n")
L.append("## Cell table (mean over seeds at the final step; tau_m = median first step with mem >= thr, 'cN' = N censored seeds)")
L.append("| h | d | d/h | A (alpha) | A sd | M (mem) | M sd | tau_m |"); L.append("|---|---|---|---|---|---|---|---|")
for h in HS:
    for d in DS: c = cells[(h, d)]; L.append(f"| {h} | {d} | {c['ratio']:.4f} | {f(c['A'])} | {f(c['A_sd'])} | {f(c['M'])} | {f(c['M_sd'])} | {ft(c)} |")
L.append("\n## T1 collapse (isotonic R2 of the 30 cell means against one variable)")
for name, T in (("A = alpha at final", T1A), ("M = mem at final", T1M)):
    if T is None: L.append(f"- {name}: not available"); continue
    L.append(f"- {name}: " + "; ".join(f"R2[{k}] = {v[0]:.3f} ({v[1]})" for k, v in T["res"].items()) + f" -> **{T['label']}**")
if T2: L.append(f"\n## T2 equal-load pairs (d/h within x1.25): {T2['ok']}/{T2['n']} pairs within the pooled seed SD {T2['pooled_sd']:.3f} -> **{T2['label']}**")
if T2:
    for k1, k2, dA in T2["pairs"]: L.append(f"  - (d{k1[1]},h{k1[0]}) vs (d{k2[1]},h{k2[0]}): |dA| = {dA:.3f}")
L.append("\n## T3 shrink with width: D(h) = tau_m(h, d_max)/tau_m(h, d_min); G(h) = A(h, d_min) - A(h, d_max); bootstrap SD over seeds")
L.append("| h | D(h) | D sd | censored (d_min, d_max) | G(h) | G sd |"); L.append("|---|---|---|---|---|---|")
for o in T3["rows"]: L.append(f"| {o['h']} | {f(o['D'], 2) if o['D'] is not None else '>' } | {f(o['D_sd'], 2)} | {o['D_cens']} | {f(o['G'])} | {f(o['G_sd'])} |")
L.append(f"- D verdict {T3['vD']}; G verdict {T3['vG']} -> **{T3['label']}**")
L.append(f"\n## T4 onset order within each width (seeds with tau_m non-decreasing in d, of {len(SEEDS)}): " + ", ".join(f"h{h}: {v}" for h, v in T4["per_h"].items()) + f" -> {T4['passing']}/{len(HS)} widths pass -> **{T4['label']}**")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); open(a.out + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
with open(a.out + "_cells.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["h", "d", "ratio", "A", "A_sd", "M", "M_sd", "tau_med", "tau_cens", "n"])
    for h in HS:
        for d in DS: c = cells[(h, d)]; w.writerow([h, d, f"{c['ratio']:.6f}", f(c["A"], 4), f(c["A_sd"], 4), f(c["M"], 4), f(c["M_sd"], 4), int(c["tau_med"]), c["tau_cens"], c["n"]])
