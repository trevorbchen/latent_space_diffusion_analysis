#!/usr/bin/env python3
"""PD3 removal-ladder readouts, by the letter of LADDER_PREREG.md v3: per-run and per-cell tables, G_r, rung status, T1-T4, divergence watch.
Usage: python3 scripts/pd3_readouts.py [--csv 'pd3_runs/analysis/zeropad_*.csv'] [--logs 'pd3_runs/logs/pd3_zeropad_*_lad*.txt'] [--gs0 G_S0] [--out pd3_runs/analysis/pd3_readouts]
Signal-subspace readouts at t = 0.1 from synthetic_variant_analyze.py CSVs; full-space mem is reported but is not a readout (null-coordinate floor)."""
import argparse, csv, glob, math, os, re, statistics as st
ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="pd3_runs/analysis/zeropad_*.csv"); ap.add_argument("--logs", default="pd3_runs/logs/pd3_zeropad_*_lad*.txt")
ap.add_argument("--out", default="pd3_runs/analysis/pd3_readouts"); ap.add_argument("--g0", type=float, default=0.693, help="PD1 h256 reference gap")
ap.add_argument("--gs0", type=float, default=None, help="G at S0 from PD2 h256 DiT cells, when available"); ap.add_argument("--order", default="S0,R1,R2,R3a,R3,R4,R5,R6,R7,R8")
ap.add_argument("--steps", type=int, default=1_000_000); ap.add_argument("--mem_thr", type=float, default=0.05); a = ap.parse_args()
ORDER = a.order.split(","); PRESENT, ABSENT = 0.5 * a.g0, 0.2 * a.g0
runs = {}
for p in sorted(glob.glob(a.csv)):
    rows = list(csv.DictReader(open(p)))
    if not rows or "rung" not in rows[0] or not rows[0]["rung"]: continue
    rows.sort(key=lambda r: int(float(r["step"]))); r0 = rows[0]
    runs[(r0["rung"], int(float(r0["hidden"])), int(float(r0["d_lat"])), int(float(r0["seed"])))] = rows
logs = {}
for p in glob.glob(a.logs):
    m = re.search(r"_d(\d+)_g1_n500_s(\d+)(?:_h(\d+))?_lad(\w+)\.txt$", p)
    if not m: continue
    txt = open(p, errors="replace").read()
    tr = [(int(x), float(y)) for x, y in re.findall(r"step\s+(\d+)\s*\|[^|]*\|\s*train=([-+\d.eEnainf]+)", txt)]
    pm = re.search(r"[Mm]odel params:\s*([\d,]+)", txt)
    logs[(m.group(4), int(m.group(3) or 256), int(m.group(1)), int(m.group(2)))] = dict(train=tr, params=int(pm.group(1).replace(",", "")) if pm else None)
def diverged(tr):
    base = dict(tr).get(50000)
    if base is None or base <= 0: return None, None
    worst = 0.0
    for stp, v in tr:
        if stp <= 50000: continue
        if not math.isfinite(v): return True, float("inf")
        worst = max(worst, v / base)
    return worst > 10, worst
def fin(rows):
    f = [r for r in rows if int(float(r["step"])) == a.steps]; return f[-1] if f else None
def tau(rows):
    for r in rows:
        if float(r["mem_sig"]) >= a.mem_thr: return int(float(r["step"]))
    return None
per_run = []
for key, rows in sorted(runs.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][1], -kv[0][2], kv[0][3])):
    f = fin(rows)
    if f is None: continue
    dv, worst = diverged(logs.get(key, {}).get("train", []))
    per_run.append(dict(rung=key[0], h=key[1], d=key[2], seed=key[3], A=float(f["alpha_t0.1"]), M=float(f["mem_sig"]), E=float(f["err_sig_t0.1"]), G=float(f["gap_sig_t0.1"]),
                        C=float(f["corrected_err_per_dim"]), mem_full=float(f["mem_full"]), tau=tau(rows), diverged=dv, worst=worst, params=logs.get(key, {}).get("params")))
def cell(rung, h, d):
    rs = [r for r in per_run if (r["rung"], r["h"], r["d"]) == (rung, h, d)]
    if not rs: return None
    mean = lambda k: st.mean(r[k] for r in rs); sd = lambda k: (st.stdev(r[k] for r in rs) if len(rs) > 1 else 0.0)
    taus = [r["tau"] for r in rs]; cens = sum(t is None for t in taus); tmed = st.median([t if t is not None else a.steps for t in taus])
    return dict(rung=rung, h=h, d=d, n=len(rs), A=mean("A"), A_sd=sd("A"), M=mean("M"), M_sd=sd("M"), E=mean("E"), C=mean("C"), tau_med=tmed, tau_cens=cens, diverged=any(r["diverged"] for r in rs), params=rs[0]["params"])
cells = {}
for (rung, h) in sorted({(r["rung"], r["h"]) for r in per_run}, key=lambda x: (ORDER.index(x[0]) if x[0] in ORDER else 99, x[1])):
    for d in (8, 160):
        c = cell(rung, h, d)
        if c: cells[(rung, h, d)] = c
def status(G): return "DELAY PRESENT" if G >= PRESENT else ("DELAY ABSENT" if G <= ABSENT else "PARTIAL")
rungs = []   # width-256 ladder rungs in order
for rung in ORDER:
    c8, c160 = cells.get((rung, 256, 8)), cells.get((rung, 256, 160))
    if not (c8 and c160): continue
    G = c8["A"] - c160["A"]; t8, t160 = c8["tau_med"], c160["tau_med"]; both_cens = c160["tau_cens"] == c160["n"]
    rtau = (None if c8["tau_cens"] == c8["n"] else (a.steps / t8 if both_cens else t160 / t8))
    rungs.append(dict(rung=rung, G=G, status=("DIVERGED" if (c8["diverged"] or c160["diverged"]) else status(G)), rtau=rtau, rtau_lb=both_cens, both_cens=both_cens, c8=c8, c160=c160))
L = []; w = L.append
w(f"# PD3 removal ladder: wave readouts (generated from {len(per_run)} finished runs; LADDER_PREREG.md v3 labels)\n")
w(f"G_0 = {a.g0:.3f} (PD1 h 256). Rung status: PRESENT if G_r >= 0.5 G_0 = {PRESENT:.3f}; ABSENT if G_r <= 0.2 G_0 = {ABSENT:.3f}; PARTIAL between. tau = first checkpoint with mem_sig >= {a.mem_thr}; 'cens' = never by 1M.\n")
w("## Per run (1M, signal subspace, t = 0.1)\n| rung | h | d | seed | alpha | mem_sig | tau | err_sig | gap_sig | C | mem_full | train/train50k max | diverged | params |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in per_run:
    w(f"| {r['rung']} | {r['h']} | {r['d']} | {r['seed']} | {r['A']:.3f} | {r['M']:.3f} | {r['tau'] if r['tau'] is not None else 'cens'} | {r['E']:.3f} | {r['G']:.2f} | {r['C']:.3f} | {r['mem_full']:.3f} | {('%.2f' % r['worst']) if r['worst'] is not None else 'n/a'} | {r['diverged'] if r['diverged'] is not None else 'n/a'} | {r['params'] if r['params'] else 'n/a'} |")
w("\n## Cells (seed mean, SD)\n| rung | h | d | n | alpha | sd | mem_sig | sd | err_sig | C | tau median | censored | params |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for c in cells.values():
    w(f"| {c['rung']} | {c['h']} | {c['d']} | {c['n']} | {c['A']:.3f} | {c['A_sd']:.3f} | {c['M']:.3f} | {c['M_sd']:.3f} | {c['E']:.3f} | {c['C']:.3f} | {int(c['tau_med'])}{'*' if c['tau_cens'] else ''} | {c['tau_cens']}/{c['n']} | {c['params'] if c['params'] else 'n/a'} |")
w("(* median includes censored runs counted at 1M)\n")
w("## Ladder at width 256\n| rung | G_r = A(8) - A(160) | G_r / G_0 | status | tau(8) | tau(160) | Rtau |\n|---|---|---|---|---|---|---|")
for r in rungs:
    rt = "undefined (d 8 censored)" if r["rtau"] is None else (f">= {r['rtau']:.2f}" if r["rtau_lb"] else f"{r['rtau']:.2f}")
    w(f"| {r['rung']} | {r['G']:.3f} | {r['G'] / a.g0:.2f} | {r['status']} | {int(r['c8']['tau_med'])}{'*' if r['c8']['tau_cens'] else ''} | {int(r['c160']['tau_med'])}{'*' if r['c160']['tau_cens'] else ''} | {rt} |")
w("")
# T1
k = next((r for r in rungs if r["status"] == "DELAY PRESENT"), None); last = rungs[-1]["rung"] if rungs else None
w("## Labels, by the letter")
if k: w(f"- T1 return rung: k* = {k['rung']} (G = {k['G']:.3f}); the component removed at {k['rung']} is NECESSARY for the escape, given everything removed before it.")
else: w(f"- T1 return rung: no rung through {last} is PRESENT (statuses: " + ", ".join(f"{r['rung']} {r['status']}" for r in rungs) + "). NO RETURN so far; the ladder continues.")
# T2
Gs = ([("S0", a.gs0)] if a.gs0 is not None else []) + [(r["rung"], r["G"]) for r in rungs]
rises = [(Gs[i][0], Gs[i][1] - Gs[i - 1][1]) for i in range(1, len(Gs))]
if rises:
    big = max(rises, key=lambda x: x[1]); lab = "SINGLE COMPONENT" if big[1] >= 0.5 * a.g0 else ("DISTRIBUTED" if big[1] < 0.25 * a.g0 else "SHARED")
    two = sorted(rises, key=lambda x: -x[1])[:2]
    w(f"- T2 attribution over the rungs available: rises " + ", ".join(f"{r}: {d:+.3f}" for r, d in rises) + f"; largest {big[0]} {big[1]:+.3f} = {big[1] / a.g0:.2f} G_0 -> {lab}" + (f" (two largest: {two[0][0]}, {two[1][0]})" if lab == "SHARED" and len(two) > 1 else "") + ("" if a.gs0 is not None else "; the S0 -> R1 rise needs G_S0 from the PD2 h 256 DiT cells (pass --gs0)") + ".")
else: w("- T2: needs at least two rungs.")
# T3
drops = [(Gs[i][0], Gs[i][1] - Gs[i - 1][1]) for i in range(1, len(Gs)) if Gs[i][1] < Gs[i - 1][1] - 0.03]
w("- T3 monotonicity: " + ("MONOTONE over the rungs available." if not drops else "NOT MONOTONE: " + ", ".join(f"{r} lowers G by {-d:.3f}" for r, d in drops) + "."))
# T4
kt = next((r for r in rungs if r["both_cens"] or (r["rtau"] is not None and r["rtau"] >= 2)), None)
if kt: w(f"- T4 onset: k_tau = {kt['rung']} (tau(160) {'censored in every seed' if kt['both_cens'] else 'Rtau %.2f' % kt['rtau']}); ONSET RETURN at {kt['rung']}; " + (f"k_tau {'=' if k and k['rung'] == kt['rung'] else '!='} k*." if k else "k* not yet defined."))
else: w("- T4 onset: no rung so far has tau(160) censored in every seed or Rtau >= 2; no ONSET RETURN yet.")
dv = [r for r in per_run if r["diverged"]]
w(f"- Divergence watch: {len(dv)} of {len(per_run)} runs DIVERGED" + (": " + ", ".join(f"{r['rung']} d{r['d']} s{r['seed']}" for r in dv) if dv else "") + f"; largest train/train50k ratio {max((r['worst'] for r in per_run if r['worst'] is not None), default=float('nan')):.2f}.")
w("- Side readouts: alpha(8) along the ladder " + ", ".join(f"{r['rung']} {r['c8']['A']:.3f}" for r in rungs) + "; alpha(160) " + ", ".join(f"{r['rung']} {r['c160']['A']:.3f}" for r in rungs) + "; mem_sig(160) " + ", ".join(f"{r['rung']} {r['c160']['M']:.3f}" for r in rungs) + ".")
# Parameter-matched control (LADDER_PREREG.md v3): cells at widths other than 256, judged against the PD1 reference gap at that width
GREF = {64: 0.337, 128: 0.667, 256: 0.693, 512: 0.760, 1024: 0.801, 2048: 0.519}
def gref(h):
    if h in GREF: return GREF[h]
    lo = max(x for x in GREF if x < h); hi = min(x for x in GREF if x > h)
    f = (math.log2(h) - math.log2(lo)) / (math.log2(hi) - math.log2(lo)); return GREF[lo] + f * (GREF[hi] - GREF[lo])
ctrl = []
for (rung, h) in sorted({(r["rung"], r["h"]) for r in per_run if r["h"] != 256}, key=lambda x: (ORDER.index(x[0]) if x[0] in ORDER else 99, x[1])):
    c8, c160 = cells.get((rung, h, 8)), cells.get((rung, h, 160))
    if not (c8 and c160): continue
    G = c8["A"] - c160["A"]; gr = gref(h); under = c160["C"] > 2.0
    stt = "DIVERGED" if (c8["diverged"] or c160["diverged"]) else ("DELAY PRESENT" if G >= 0.5 * gr else ("DELAY ABSENT" if G <= 0.2 * gr else "PARTIAL"))
    ctrl.append(dict(rung=rung, h=h, G=G, gref=gr, status=stt, under=under, c8=c8, c160=c160))
if ctrl:
    w("\n## Parameter-matched control (widths other than 256; G_ref(h) interpolated log2-linearly from the PD1 MLP gaps " + ", ".join(f"h{x} {v:.3f}" for x, v in sorted(GREF.items())) + "; UNDERFIT if d-160 C at 1M > 2.0)")
    w("| rung | h | params d160 | alpha(8) | alpha(160) | mem_sig(160) | C(160) | G | G_ref(h) | G / G_ref | status | UNDERFIT | tau(8) | tau(160) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in ctrl:
        w(f"| {c['rung']} | {c['h']} | {c['c160']['params'] if c['c160']['params'] else 'n/a'} | {c['c8']['A']:.3f} | {c['c160']['A']:.3f} | {c['c160']['M']:.3f} | {c['c160']['C']:.3f} | {c['G']:.3f} | {c['gref']:.3f} | {c['G'] / c['gref']:.2f} | {c['status']} | {'YES' if c['under'] else 'no'} | {int(c['c8']['tau_med'])}{'*' if c['c8']['tau_cens'] else ''} | {int(c['c160']['tau_med'])}{'*' if c['c160']['tau_cens'] else ''} |")
    if k:
        ki = [r["rung"] for r in rungs].index(k["rung"]); prev = rungs[ki - 1]["rung"] if ki > 0 else None
        A = next((c for c in ctrl if c["rung"] == prev and c["h"] < 256), None); B = next((c for c in ctrl if c["rung"] == k["rung"] and c["h"] > 256), None)
        if A and B:
            Ap = A["status"] == "DELAY PRESENT" and not A["under"]; Bp = B["status"] == "DELAY PRESENT"
            if A["under"]: lab = "COMPONENT" if Bp else "UNRESOLVED"
            else: lab = "COMPONENT" if (Bp and not Ap) else ("CAPACITY" if (Ap and not Bp) else ("EITHER" if (Ap and Bp) else "JOINT"))
            w(f"- Control label for the T1 transition {prev} -> {k['rung']}: A SHRINK = {prev}@{A['h']} {A['status']}{' (UNDERFIT)' if A['under'] else ''} (G {A['G']:.3f} vs G_ref {A['gref']:.3f}); B WIDEN = {k['rung']}@{B['h']} {B['status']} (G {B['G']:.3f} vs G_ref {B['gref']:.3f}) -> **{lab}**.")
        else: w(f"- Control label for {prev} -> {k['rung']}: waiting for " + ", ".join(x for x, ok in (("A SHRINK", A), ("B WIDEN", B)) if not ok) + ".")
open(a.out + ".md", "w").write("\n".join(L) + "\n")
with open(a.out + "_cells.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(next(iter(cells.values())).keys())); wr.writeheader(); wr.writerows(cells.values())
print("\n".join(L))
