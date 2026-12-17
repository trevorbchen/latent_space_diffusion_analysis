"""Summarize the one-seed FFN screen without assigning an exclusive cause."""
import argparse
import csv
import math
from pathlib import Path


def summarize(directory):
    result = {}
    for path in sorted(directory.glob("zeropad*.csv")):
        for row in csv.DictReader(path.open()):
            if int(row["seed"]) != 42:
                continue
            key = (row["rung"], int(row["hidden"]), int(row["d_lat"]))
            result.setdefault(key, {})[int(row["step"])] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = summarize(args.baselines)
    data.update(summarize(args.analysis))
    cases = [("R3", 256), ("R4", 256), ("F0", 256), ("F1", 256),
             ("F2", 256), ("R3", 108), ("R4", 636)]
    new_cases = cases[2:]
    completed = sum(1_000_000 in data.get((r, h, d), {})
                    for r, h in new_cases for d in (8, 160))
    lines = ["# PD4 one-seed FFN causal screen", "",
             f"Seed 42 only. New runs analyzed to 1M: {completed}/10. "
             "R3/R4 at width 256 are historical baselines.", "",
             "No exclusive width/parameter/projection attribution is assigned automatically.", "",
             "| case | d | last step | alpha | copying | signal error | C | first copying >=5% | endpoint reading |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    endpoints = {}
    for rung, hidden in cases:
        for dim in (8, 160):
            series = data.get((rung, hidden, dim), {})
            if not series:
                lines.append(f"| {rung}@{hidden} | {dim} | pending | | | | | | |"); continue
            step = max(series)
            row = series[step]
            alpha, copying, error, corrected = (
                float(row[k]) for k in
                ("alpha_t0.1", "mem_sig", "err_sig_t0.1", "corrected_err_per_dim"))
            tau = next((s for s, r in sorted(series.items()) if float(r["mem_sig"]) >= .05), None)
            tau_text = str(tau) if tau is not None else f">{step} (censored)"
            reading = "interim"
            if step == 1_000_000:
                if not all(math.isfinite(v) for v in (alpha, copying, error, corrected)):
                    reading = "nonfinite; unresolved"
                elif dim == 8:
                    reading = "companion crosses" if tau is not None else "companion fails power check"
                else:
                    companion = data.get((rung, hidden, 8), {})
                    if 1_000_000 not in companion:
                        reading = "await d=8 companion"
                    elif not any(float(r["mem_sig"]) >= .05 for r in companion.values()):
                        reading = "unresolved: companion fails power check"
                    elif copying <= .01 and alpha <= .15 and error <= 2.1 and corrected <= .1:
                        reading = "selective low-copy candidate"
                    elif error > 2.1 or corrected > .1:
                        reading = "quality gate fails"
                    else:
                        reading = "does not meet low-copy criteria"
                endpoints[rung, hidden, dim] = reading
            lines.append(f"| {rung}@{hidden} | {dim} | {step} | {alpha:.3f} | "
                         f"{copying:.4f} | {error:.3f} | {corrected:.4f} | {tau_text} | {reading} |")
    lines += ["", "The endpoint gates are exploratory and predeclared in FFN_CAUSAL_SCREEN.md. "
              "No crossing by 1M is a censored observation, not permanent nonmemorization.", "",
              "F0 matches R3's GELU approximation in the one-projection block. F1 retains two "
              "trainable projections at inner width 256. F2 freezes R3's output projection "
              "and preserves its initial function; total and trainable parameter counts differ.", "",
              "Inspect all curves and the parameter-matched controls before choosing the next "
              "intervention. Transfer any candidate to the intact DiT before claiming a DiT result."]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out}; {completed}/10 new runs analyzed to 1M.")


if __name__ == "__main__":
    main()
