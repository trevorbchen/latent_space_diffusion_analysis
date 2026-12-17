"""PD1 generalization readout (not pre-registered; promised in ICML_RESULTS.md 2026-12-03): does the population-score error at the final step collapse onto d/h the way alpha does, and where is it smallest?
Analyzer columns used (synthetic_variant_analyze.py, t = 0.1, signal subspace, 4096 held-out points):
  err_sig_t0.1 = mean ||P(s_theta - s*)||^2   error against the TRUE (population) score: the generalization error of the learned score
  gap_sig_t0.1 = mean ||P(s_emp - s*)||^2     empirical-vs-population gap: a property of the training set, the error a perfectly memorizing model would have
  corrected_err_per_dim                      full-space population score error per coordinate, recovered from the logged test loss by the DSM identity
Readouts: cell means at the final step of E = err_sig, E/gap, C = corrected error; isotonic R2 against log(d/h), log d, log h (best direction);
a direction-free collapse check on cells that share an exact d/h (mean |difference| within exact-ratio pairs vs within same-d and same-h pairs, in units of the SD of all cell means);
and the location of the minimum error.
  python3 pd1_generalization.py --csv pd1_runs/analysis/pd1.csv --out pd1_runs/analysis/pd1_generalization"""
import argparse, csv, math, os, statistics as st
from collections import defaultdict
from itertools import combinations
ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True); ap.add_argument("--final", type=int, default=1_000_000); a = ap.parse_args()
NAN = float("nan")
def fl(v):
    try: return float(v)
    except (TypeError, ValueError): return NAN
def isnan(x): return isinstance(x, float) and math.isnan(x)
def mean(xs): xs = [x for x in xs if not isnan(x)]; return st.mean(xs) if xs else NAN
def sd(xs): xs = [x for x in xs if not isnan(x)]; return st.pstdev(xs) if len(xs) > 1 else NAN
def f(x, p=3): return "-" if x is None or isnan(x) else f"{x:.{p}f}"
runs = defaultdict(dict)
for r in csv.DictReader(open(a.csv)):
    if int(r["step"]) != a.final: continue
    runs[(int(r["hidden"]), int(r["d_lat"]))][int(r["seed"])] = dict(A=fl(r["alpha_t0.1"]), E=fl(r["err_sig_t0.1"]), G=fl(r["gap_sig_t0.1"]), C=fl(r["corrected_err_per_dim"]), M=fl(r["mem_sig"]))
HS = sorted({h for h, _ in runs}); DS = sorted({d for _, d in runs})
cells = {}
for (h, d), by_seed in runs.items():
    vals = list(by_seed.values())
    cells[(h, d)] = dict(h=h, d=d, ratio=d / h, n=len(vals), A=mean([v["A"] for v in vals]), E=mean([v["E"] for v in vals]), E_sd=sd([v["E"] for v in vals]), G=mean([v["G"] for v in vals]),
                         En=mean([v["E"] / v["G"] for v in vals]), En_sd=sd([v["E"] / v["G"] for v in vals]), C=mean([v["C"] for v in vals]), C_sd=sd([v["C"] for v in vals]), M=mean([v["M"] for v in vals]))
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
XS = (("log(d/h)", lambda c: math.log(c["ratio"])), ("log d", lambda c: math.log(c["d"])), ("log h", lambda c: math.log(c["h"])))
def iso_table(key):
    cs = [c for c in cells.values() if not isnan(c[key])]; y = [c[key] for c in cs]
    return {name: iso_r2([fx(c) for c in cs], y) for name, fx in XS}
def pair_check(key):
    cs = list(cells.values()); tot_sd = sd([c[key] for c in cs]); out = {}
    for name, same in (("exact d/h", lambda p, q: abs(p["ratio"] - q["ratio"]) < 1e-9), ("same d", lambda p, q: p["d"] == q["d"]), ("same h", lambda p, q: p["h"] == q["h"])):
        diffs = [abs(p[key] - q[key]) for p, q in combinations(cs, 2) if same(p, q)]
        out[name] = (mean(diffs) / tot_sd if diffs else NAN, len(diffs))
    return out
L = [f"# PD1 generalization readout ({a.csv}; final step {a.final}; {len(cells)} cells, h {HS}, d {DS})"]
L.append("E = err_sig: squared error of the learned score against the population score in the signal subspace at t = 0.1 (lower = better generalization); G = gap_sig: the same quantity for the empirical score (what a perfect memorizer would score); E/G = 1 means the model is as far from the truth as the training-set score is; C = corrected full-space error per coordinate from the logged test loss.\n")
L.append("## Cell table (mean over seeds at the final step)")
L.append("| h | d | d/h | alpha | mem_sig | E | E sd | G | E/G | C | C sd |"); L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for h in HS:
    for d in DS:
        c = cells[(h, d)]; L.append(f"| {h} | {d} | {c['ratio']:.4f} | {f(c['A'])} | {f(c['M'])} | {f(c['E'], 2)} | {f(c['E_sd'], 2)} | {f(c['G'], 2)} | {f(c['En'])} | {f(c['C'], 4)} | {f(c['C_sd'], 4)} |")
L.append("\n## Isotonic R2 of the 30 cell means against one variable (best direction in parentheses)")
for key, label in (("A", "alpha (reference)"), ("E", "E = err_sig"), ("En", "E/G"), ("C", "C = corrected error per dim")):
    T = iso_table(key); L.append(f"- {label}: " + "; ".join(f"R2[{k}] = {f(v[0])} ({v[1]})" for k, v in T.items()))
L.append("\n## Direction-free collapse check: mean |difference| between cell means, in units of the SD of all 30 cell means (smaller = the two cells agree)")
L.append("| readout | cells sharing an exact d/h | cells sharing d | cells sharing h |"); L.append("|---|---|---|---|")
for key, label in (("A", "alpha"), ("E", "E"), ("En", "E/G"), ("C", "C")):
    P = pair_check(key); L.append(f"| {label} | " + " | ".join(f"{f(P[k][0], 2)} (n={P[k][1]})" for k in ("exact d/h", "same d", "same h")) + " |")
L.append("\n## Where generalization error is smallest")
for key, label in (("E", "E"), ("En", "E/G"), ("C", "C")):
    cs = sorted(cells.values(), key=lambda c: c[key]); L.append(f"- {label}: minimum at " + ", ".join(f"(h{c['h']}, d{c['d']}, d/h {c['ratio']:.4f}: {f(c[key], 3)}, alpha {f(c['A'])})" for c in cs[:3]) + f"; maximum at (h{cs[-1]['h']}, d{cs[-1]['d']}, d/h {cs[-1]['ratio']:.4f}: {f(cs[-1][key], 3)})")
# E vs alpha along the curve: bin by ratio
L.append("\n## E and E/G along the d/h axis (cells pooled at identical d/h)")
by_ratio = defaultdict(list)
for c in cells.values(): by_ratio[round(c["ratio"], 6)].append(c)
L.append("| d/h | cells | alpha | E | E/G | C |"); L.append("|---|---|---|---|---|---|")
for r in sorted(by_ratio): cs = by_ratio[r]; L.append(f"| {r:.4f} | {len(cs)} | {f(mean([c['A'] for c in cs]))} | {f(mean([c['E'] for c in cs]), 2)} | {f(mean([c['En'] for c in cs]))} | {f(mean([c['C'] for c in cs]), 4)} |")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); open(a.out + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
