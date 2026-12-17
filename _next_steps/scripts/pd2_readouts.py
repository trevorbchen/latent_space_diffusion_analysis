"""PD2 pre-registered readouts (PD2_PREREG.md, written 2026-12-14): D1 DiT collapse, D2 DiT onset order, D3 DiT d-dependence, X1 h4096 continuation, X2 cross-architecture law.
Inputs: the PD1 analyzer CSV (30 PD1 cells) and the PD2 per-run analyzer CSVs written by pd2_controller.py; parameter counts parsed from run logs ("Model params: N").
Runs on partial data: each test reports how many of its cells are present and gives a letter label only when complete (provisional values otherwise).
  python3 pd2_readouts.py --pd1-csv pd1_runs/analysis/pd1.csv --pd2-csv 'pd2_runs/analysis/*/*.csv' \
      --logs 'pd1_runs/logs/pd1_h*_d*_s*.txt' 'pd2_runs/logs/*/pd2_*.txt' --out pd2_runs/analysis/pd2_readouts"""
import argparse, csv, glob, math, os, re, statistics as st
from collections import defaultdict
ap = argparse.ArgumentParser()
ap.add_argument("--pd1-csv", required=True); ap.add_argument("--pd2-csv", nargs="+", required=True); ap.add_argument("--logs", nargs="*", default=[]); ap.add_argument("--out", required=True)
ap.add_argument("--final", type=int, default=1_000_000); ap.add_argument("--mem_thr", type=float, default=0.05); ap.add_argument("--tol", type=float, default=0.022)
a = ap.parse_args(); FINAL = a.final
DIT_HS = [64, 128, 256, 512]; DS = [8, 16, 40, 80, 160]; SEEDS = [42, 43, 44]; H4096 = 4096; NAN = float("nan")
def fl(v):
    try: return float(v)
    except (TypeError, ValueError): return NAN
def isnan(x): return isinstance(x, float) and math.isnan(x)
def mean(xs): xs = [x for x in xs if not isnan(x)]; return st.mean(xs) if xs else NAN
def sd(xs): xs = [x for x in xs if not isnan(x)]; return st.pstdev(xs) if len(xs) > 1 else NAN
def f(x, p=3): return "-" if x is None or isnan(x) else f"{x:.{p}f}"
# ---- load
rows = []
def load(path, src):
    for r in csv.DictReader(open(path)):
        arch = (r.get("arch") or "mlp").lower()
        if "_adit" in (r.get("run") or "") or "_adit" in os.path.basename(path): arch = "dit"
        rows.append(dict(arch=arch, h=int(r["hidden"]), d=int(r["d_lat"]), s=int(r["seed"]), step=int(r["step"]), alpha=fl(r.get("alpha_t0.1")), mem=fl(r.get("mem_sig")), src=src))
load(a.pd1_csv, "pd1"); n_pd2_files = 0
for g in a.pd2_csv:
    for p in sorted(glob.glob(g)): load(p, "pd2"); n_pd2_files += 1
series = defaultdict(dict)
for r in rows: series[(r["arch"], r["h"], r["d"], r["s"])][r["step"]] = r
def final(arch, h, d, s, k):
    r = series.get((arch, h, d, s), {}).get(FINAL); return r[k] if r else NAN
def tau(arch, h, d, s):
    ser = series.get((arch, h, d, s), {})
    if FINAL not in ser: return "missing"
    for step in sorted(ser):
        if step > 1 and not isnan(ser[step]["mem"]) and ser[step]["mem"] >= a.mem_thr: return step
    return None   # censored at FINAL
cells = {}
for key in sorted({(r["arch"], r["h"], r["d"]) for r in rows}):
    arch, h, d = key; al = [final(arch, h, d, s, "alpha") for s in SEEDS]; me = [final(arch, h, d, s, "mem") for s in SEEDS]; ta = [tau(arch, h, d, s) for s in SEEDS]
    tc = [t if isinstance(t, int) else FINAL for t in ta]
    cells[key] = dict(arch=arch, h=h, d=d, ratio=d / h, A=mean(al), A_sd=sd(al), M=mean(me), M_sd=sd(me), alphas=al, mems=me, taus=ta, tau_med=st.median(tc), tau_cens=sum(t is None for t in ta), n=sum(not isnan(x) for x in al))
# ---- parameter counts from logs
PARAMS = {}
pat1 = re.compile(r"pd1_h(\d+)_d(\d+)_s\d+\.txt$"); pat2 = re.compile(r"pd2_zeropad_di5_d(\d+)_g1_n500_s\d+(?:_h(\d+))?(_adit_T8_L4)?\.txt$")
for g in a.logs:
    for p in glob.glob(g):
        b = os.path.basename(p); m1 = pat1.search(b); m2 = pat2.search(b)
        if m1: key = ("mlp", int(m1[1]), int(m1[2]))
        elif m2: key = ("dit" if m2[3] else "mlp", int(m2[2] or 256), int(m2[1]))
        else: continue
        if key in PARAMS: continue
        for line in open(p, errors="ignore"):
            m = re.search(r"Model params:\s*([\d,]+)", line)
            if m: PARAMS[key] = int(m[1].replace(",", "")); break
# ---- isotonic (PAVA) fit and R2 (same implementation as pd1_readouts.py)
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
def collapse_test(cs, key="A"):
    pts = [(c, c[key]) for c in cs if not isnan(c[key])]
    if len(pts) < 6: return None
    y = [v for _, v in pts]; res = {}
    for name, fx in (("log(d/h)", lambda c: math.log(c["ratio"])), ("log d", lambda c: math.log(c["d"])), ("log h", lambda c: math.log(c["h"]))):
        res[name] = iso_r2([fx(c) for c, _ in pts], y)
    r_ratio = res["log(d/h)"][0]; r_single = max(res["log d"][0], res["log h"][0])
    lab = "CAPACITY COLLAPSE" if (r_ratio >= 0.90 and r_ratio - r_single >= 0.10) else ("NO COLLAPSE" if (r_ratio < 0.70 or r_ratio <= r_single) else "PARTIAL")
    return dict(res=res, label=lab, n=len(pts))
def complete(arch, hs):
    exp = [(arch, h, d) for h in hs for d in DS]; done = [k for k in exp if k in cells and cells[k]["n"] == len(SEEDS)]
    return len(done), len(exp), [k for k in exp if k not in done]
# ---- D1
dit_cells = [c for c in cells.values() if c["arch"] == "dit"]
D1 = collapse_test(dit_cells, "A"); D1M = collapse_test(dit_cells, "M"); d1_done, d1_exp, d1_missing = complete("dit", DIT_HS)
# ---- D2: onset order within each DiT width (PD1's T4 rule per width; label thresholds from PD2_PREREG)
def onset_order(arch, hs):
    per_h = {}
    for h in hs:
        ok = 0; comp = True
        for si, s in enumerate(SEEDS):
            ts = []
            for d in DS:
                c = cells.get((arch, h, d)); t = c["taus"][si] if c else "missing"
                if t == "missing": comp = False; break
                ts.append(float("inf") if t is None else t)
            if not comp: break
            ok += all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1))
        per_h[h] = ok if comp else None
    done = {h: v for h, v in per_h.items() if v is not None}; passing = sum(v == len(SEEDS) for v in done.values()); failing = len(done) - passing
    lab = "HOLDS AT EVERY WIDTH" if passing >= 3 else ("WIDTH-LIMITED" if failing >= 2 else "PARTIAL")
    return dict(per_h=per_h, passing=passing, failing=failing, label=lab, complete=len(done) == len(hs))
D2 = onset_order("dit", DIT_HS)
# ---- D3: d-dependence at each DiT width
def d_dependence(arch, hs):
    out = {}
    for h in hs:
        vals = [cells[(arch, h, d)]["A"] for d in DS if (arch, h, d) in cells and not isnan(cells[(arch, h, d)]["A"])]
        out[h] = ((max(vals) - min(vals)) if len(vals) >= 2 else NAN, len(vals))
    comp = all(v[1] == len(DS) for v in out.values())
    lab = "NO D-DEPENDENCE (D1 not applicable)" if comp and all(v[0] < 0.10 for v in out.values()) else ("D-DEPENDENCE PRESENT (D1 applies)" if any(not isnan(v[0]) and v[0] >= 0.10 for v in out.values()) else "INCOMPLETE")
    return dict(ranges=out, label=lab, complete=comp)
D3 = d_dependence("dit", DIT_HS)
# ---- X1: PD1 isotonic curve (decreasing in log(d/h), fitted on the 30 PD1 cell means; tied x pooled to one value) predicts the 15 h4096 runs
pd1_cells = [c for c in cells.values() if c["arch"] == "mlp" and c["h"] != H4096 and not isnan(c["A"])]
pts = sorted((math.log(c["ratio"]), c["A"]) for c in pd1_cells); xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
fit = [-v for v in pava([-v for v in ys])]; curve = defaultdict(list)
for x, v in zip(xs, fit): curve[x].append(v)
cx = sorted(curve); cy = [st.mean(curve[x]) for x in cx]
def predict(ratio):
    x = math.log(ratio)
    if x <= cx[0]: return cy[0]          # below PD1's smallest d/h: the plateau value
    if x >= cx[-1]: return cy[-1]
    for i in range(len(cx) - 1):
        if cx[i] <= x <= cx[i + 1]: t = (x - cx[i]) / (cx[i + 1] - cx[i]); return cy[i] + t * (cy[i + 1] - cy[i])
x1 = []; within = 0; observed = 0
for d in DS:
    c = cells.get(("mlp", H4096, d)); pred = predict(d / H4096)
    for si, s in enumerate(SEEDS):
        obs = c["alphas"][si] if c else NAN
        if isnan(obs): x1.append((d, s, pred, NAN, None)); continue
        ok = abs(obs - pred) <= a.tol; within += ok; observed += 1; x1.append((d, s, pred, obs, ok))
def x1_label(w): return "CONTINUES" if w >= 12 else ("BREAKS" if w <= 8 else "PARTIAL")
X1 = dict(rows=x1, within=within, observed=observed, label=x1_label(within) if observed == 15 else None, best=x1_label(within + 15 - observed), worst=x1_label(within))
# ---- X2: pooled MLP (PD1 + h4096) and DiT cells against log(d / n_params) and log(d/h)
def x_ratio(c): return math.log(c["ratio"])
def x_params(c): n = PARAMS.get((c["arch"], c["h"], c["d"])); return math.log(c["d"] / n) if n else None
def pooled(cs, fx):
    p = [(fx(c), c["A"]) for c in cs if not isnan(c["A"]) and fx(c) is not None]
    return (iso_r2([q[0] for q in p], [q[1] for q in p]) if len(p) >= 6 else (NAN, "-")), len(p)
mlp_cells = [c for c in cells.values() if c["arch"] == "mlp"]; all_cells = mlp_cells + dit_cells
X2 = {name: pooled(all_cells, fx) for name, fx in (("log(d/n_params)", x_params), ("log(d/h)", x_ratio))}
X2_ctx = {f"{arch} only vs {name}": pooled([c for c in cells.values() if c["arch"] == arch], fx) for arch in ("mlp", "dit") for name, fx in (("log(d/n_params)", x_params), ("log(d/h)", x_ratio))}
m_done, m_exp, _ = complete("mlp", [64, 128, 256, 512, 1024, 2048, H4096]); x2_complete = (m_done == m_exp and d1_done == d1_exp)
best_x = max(X2, key=lambda k: X2[k][0][0] if not isnan(X2[k][0][0]) else -1); X2_label = (f"SHARED LAW (x = {best_x})" if X2[best_x][0][0] >= 0.90 else "ARCHITECTURE-SPECIFIC") if x2_complete else None
# ---- report
def ft(c): return (f"{c['tau_med']/1e3:.0f}k" + (f" c{c['tau_cens']}" if c["tau_cens"] else "")) if c["tau_cens"] < 2 else f">{FINAL/1e3:.0f}k c{c['tau_cens']}"
L = [f"# PD2 readouts (PD1 CSV: {a.pd1_csv}; {n_pd2_files} PD2 per-run CSVs; final step {FINAL}; mem threshold {a.mem_thr}; X1 tolerance {a.tol})"]
L.append(f"Status: DiT cells complete {d1_done}/{d1_exp}; MLP h{H4096} runs with a final step {observed}/15; parameter counts known for {len(PARAMS)} (arch,h,d) cells." + ("" if not d1_missing else f" DiT cells missing or partial: {', '.join(f'h{k[1]} d{k[2]}' for k in d1_missing)}."))
L.append("\n## PD2 cell table (mean over seeds at the final step; tau_m = median first step with mem_sig >= thr, 'cN' = N censored seeds)")
L.append("| arch | h | d | d/h | n_params | n | A (alpha) | A sd | M (mem_sig) | M sd | tau_m |"); L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for c in sorted(cells.values(), key=lambda c: (c["arch"], c["h"], c["d"])):
    if c["arch"] == "mlp" and c["h"] != H4096: continue
    L.append(f"| {c['arch']} | {c['h']} | {c['d']} | {c['ratio']:.4f} | {PARAMS.get((c['arch'], c['h'], c['d']), '-')} | {c['n']} | {f(c['A'])} | {f(c['A_sd'])} | {f(c['M'])} | {f(c['M_sd'])} | {ft(c) if c['n'] else '-'} |")
L.append(f"\n## D1 DiT collapse (isotonic R2 of the DiT cell means; PD1 thresholds) -- {'complete' if d1_done == d1_exp else f'PROVISIONAL, {d1_done}/{d1_exp} cells'}")
for name, T in (("A = alpha at final", D1), ("M = mem_sig at final", D1M)):
    L.append(f"- {name}: " + ("fewer than 6 cells" if T is None else "; ".join(f"R2[{k}] = {v[0]:.3f} ({v[1]})" for k, v in T["res"].items()) + f" over {T['n']} cells -> **{T['label'] if d1_done == d1_exp else 'provisional ' + T['label']}**"))
L.append(f"\n## D2 DiT onset order (seeds with tau_m non-decreasing in d, of {len(SEEDS)}): " + ", ".join(f"h{h}: {'-' if v is None else v}" for h, v in D2["per_h"].items()) + f" -> {D2['passing']} pass / {D2['failing']} fail -> **{D2['label'] if D2['complete'] else 'INCOMPLETE (provisional ' + D2['label'] + ')'}**")
L.append(f"\n## D3 DiT d-dependence (max - min of cell-mean A across d, per width): " + ", ".join(f"h{h}: {f(v[0])} ({v[1]}/5 d)" for h, v in D3["ranges"].items()) + f" -> **{D3['label']}**")
L.append(f"\n## X1 h{H4096} continuation of the PD1 curve (per run; within = |obs - pred| <= {a.tol})")
L.append("PD1 isotonic curve, d/h -> A: " + " ".join(f"{math.exp(x):.4f}:{y:.3f}" for x, y in zip(cx, cy)))
L.append("| d | d/h | seed | predicted | observed | deviation | within |"); L.append("|---|---|---|---|---|---|---|")
for d, s, pred, obs, ok in X1["rows"]: L.append(f"| {d} | {d/H4096:.4f} | {s} | {pred:.3f} | {f(obs)} | {f(obs - pred) if not isnan(obs) else '-'} | {'-' if ok is None else ('yes' if ok else 'NO')} |")
L.append(f"- {X1['within']}/{X1['observed']} observed runs within tolerance" + (f" -> **{X1['label']}**" if X1["label"] else f" (15 needed; outcome range if the rest all pass / all fail: {X1['best']} / {X1['worst']})"))
L.append(f"\n## X2 cross-architecture law (isotonic R2 of pooled MLP + DiT cell means) -- {'complete' if x2_complete else 'PROVISIONAL'}")
for k, (r, n) in X2.items(): L.append(f"- pooled vs {k}: R2 = {f(r[0])} ({r[1]}) over {n} cells")
for k, (r, n) in X2_ctx.items(): L.append(f"  - context, {k}: R2 = {f(r[0])} ({r[1]}) over {n} cells")
L.append(f"- -> **{X2_label if X2_label else 'INCOMPLETE'}**")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); open(a.out + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
with open(a.out + "_cells.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["arch", "h", "d", "ratio", "n_params", "A", "A_sd", "M", "M_sd", "tau_med", "tau_cens", "n"])
    for c in sorted(cells.values(), key=lambda c: (c["arch"], c["h"], c["d"])): w.writerow([c["arch"], c["h"], c["d"], f"{c['ratio']:.6f}", PARAMS.get((c["arch"], c["h"], c["d"]), ""), f(c["A"], 4), f(c["A_sd"], 4), f(c["M"], 4), f(c["M_sd"], 4), int(c["tau_med"]), c["tau_cens"], c["n"]])
