"""Mirror PD4 readouts and logs until the screen finishes; never copy checkpoints."""
import argparse
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--attempts", type=int, default=288)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    target = repo / "_next_steps/pd4_runs"
    target.mkdir(parents=True, exist_ok=True)
    patterns = ["/analysis/***", "/baselines/***", "/logs/***", "/runs/",
                "/runs/DONE_*", "/runs/INCOMPLETE_*", "/parameter_counts.json",
                "/code_sha256.json", "/launch_record.json", "/FFN_CAUSAL_SCREEN.md",
                "/PD4_RESULTS.md"]
    cmd = ["rsync", "-az", "--timeout=90", "-e",
           "ssh -o BatchMode=yes -o ConnectTimeout=15"]
    cmd += ["--include=" + pattern for pattern in patterns]
    cmd += ["--exclude=*", "ml6:lsd/pd4/", str(target) + "/"]
    for attempt in range(1 if args.once else args.attempts):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            print(f"Mirror attempt {attempt + 1} failed: {result.stderr.strip()}", flush=True)
        else:
            subprocess.run([sys.executable, str(repo / "_next_steps/scripts/pd4_readouts.py"),
                            "--analysis", str(target / "analysis"),
                            "--baselines", str(target / "baselines"),
                            "--out", str(target / "PD4_RESULTS.md")], check=True)
            complete = list((target / "runs").glob("DONE_*"))
            incomplete = list((target / "runs").glob("INCOMPLETE_*"))
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "mirrored PD4", flush=True)
            if complete or incomplete:
                print("Screen finished" if complete else "Screen incomplete; inspect logs", flush=True)
                return
        if not args.once and attempt + 1 < args.attempts:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
