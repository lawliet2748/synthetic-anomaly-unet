"""Train the experiments one after another with identical settings (configs/train.yaml).

  python scripts/train_all.py [--exps A B C]

Each run logs to runs/<exp>/train.log; progress lines go to runs/train_all.log.
A crashed run is resumed from last.pt (exact: model + optimizer + step + data stream) up to
--max-resume times; stops at the first experiment that still fails.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--max-resume", type=int, default=2, help="automatic resumes from last.pt after a crash")
    args = ap.parse_args()
    log = open(ROOT / "runs/train_all.log", "a", encoding="utf-8")

    def say(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    for e in args.exps:
        run = ROOT / "runs" / f"exp_{e}"
        run.mkdir(parents=True, exist_ok=True)
        say(f"START exp_{e}")
        t = time.time()
        cmd = [sys.executable, "scripts/train.py", "--config", f"configs/exp_{e}.yaml"]
        with open(run / "train.log", "w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        for attempt in range(args.max_resume):
            if rc == 0 or not (run / "last.pt").exists():
                break
            say(f"exp_{e} failed (rc={rc}); resuming from last.pt (attempt {attempt + 1})")
            time.sleep(30)
            with open(run / "train.log", "a", encoding="utf-8") as fh:
                rc = subprocess.call(cmd + ["--resume"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        say(f"{'DONE' if rc == 0 else 'FAILED'} exp_{e} rc={rc} after {(time.time() - t) / 3600:.2f} h")
        if rc != 0:
            break
    say("ALL FINISHED")


if __name__ == "__main__":
    main()
