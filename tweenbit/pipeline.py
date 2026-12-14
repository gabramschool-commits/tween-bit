"""Run the whole Tween-Bit project on your own computer, safely.

    python -m tweenbit.pipeline                 full run (two models, evaluation, critic, figures, app weights)
    python -m tweenbit.pipeline --ablations     ...plus the two ablation runs and their table
    python -m tweenbit.pipeline --quick         5-10 minute smoke test with tiny settings (CPU is fine)
    python -m tweenbit.pipeline --status        only show what is finished and what is left

Stop it any time (Ctrl+C, power cut, closed laptop) and run the same command again:
finished steps are skipped and an interrupted training run continues from its last finished epoch.
Everything a step prints is also saved in logs/.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ABLATIONS = {  # name -> extra training flags
    "abl_nocopy": ["--no-copy"],
    "abl_noweight": ["--moving-weight", "0"],
}


def epochs_done(run: Path) -> int:
    try:
        return len(json.loads((run / "history.json").read_text()))
    except (OSError, ValueError):
        return 0


def newer(target: Path, *sources: Path) -> bool:
    """True if target exists, every source exists, and target is at least as new as each source."""
    if not target.exists() or not all(s.exists() for s in sources):
        return False
    t = target.stat().st_mtime
    return all(t >= s.stat().st_mtime for s in sources)


class Runner:
    def __init__(self, args):
        self.a = args
        self.root = Path("quick") if args.quick else Path(".")
        self.runs, self.results = self.root / "runs", self.root / "results"
        self.logs = self.root / "logs"
        self.report: list[tuple[str, str, float]] = []

    # ------------------------------------------------------------------ helpers
    def run(self, name: str, module: str, cmd_args: list[str]) -> None:
        cmd = [sys.executable, "-u", "-m", module, *map(str, cmd_args)]
        self.logs.mkdir(parents=True, exist_ok=True)
        log = self.logs / f"{name.replace(' ', '_')}.log"
        print(f"\n=== {name}\n    {' '.join(cmd[1:])}\n    (log: {log})", flush=True)
        t0 = time.time()
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"\n##### {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace")
            try:
                for line in proc.stdout:
                    print("    " + line, end="", flush=True)
                    fh.write(line)
                    fh.flush()
            except KeyboardInterrupt:
                proc.terminate()
                print("\n\nStopped. Run the same command again to continue where it left off.")
                sys.exit(130)
            code = proc.wait()
        if code != 0:
            print(f"\nXX  Step '{name}' failed (exit code {code}). The last lines are above and in {log}.\n"
                  f"    Fix the problem and run the same command again: finished steps are skipped.\n"
                  f"    Common fixes:  CUDA out of memory -> add --batch 32     worker/pickle/spawn error -> add --workers 0")
            sys.exit(code)
        self.report.append((name, "done", time.time() - t0))

    def skip(self, name: str, why: str) -> None:
        print(f"\n=== {name}: already done ({why}), skipping", flush=True)
        self.report.append((name, "skipped", 0.0))

    # ------------------------------------------------------------------ steps
    def train(self, name: str, head: str, epochs: int, extra: list[str]) -> Path:
        run = self.runs / name
        best = run / "best.pt"
        done = epochs_done(run)
        if not self.a.force and best.exists() and done >= epochs:
            self.skip(f"train {name}", f"{done} epochs in {run}")
            return best
        if self.a.status:
            self.report.append((f"train {name}", f"TO DO ({done}/{epochs} epochs)", 0.0))
            return best
        cmd = ["--head", head, "--out", run, "--epochs", epochs, "--batch", self.a.batch,
               "--workers", self.a.workers, *extra]
        if self.a.quick:
            cmd += ["--max-train", 2000, "--max-val", 500]
        if not self.a.force:
            cmd += ["--resume"]
        self.run(f"train {name}", "tweenbit.train", cmd)
        return best

    def step(self, name: str, target: Path, sources: list[Path], module: str, cmd: list) -> None:
        if not self.a.force and newer(target, *sources):
            self.skip(name, f"{target} is up to date")
        elif self.a.status:
            self.report.append((name, "TO DO", 0.0))
        else:
            self.run(name, module, cmd)

    def main(self) -> None:
        a = self.a
        if not Path("data/tweenbit/train.npz").exists():
            sys.exit("XX  data/tweenbit/train.npz is missing. Unzip tween-bit-data.zip into this folder "
                     "(or run: python -m tweenbit.build_dataset --download).")
        if not a.status:
            self.device_banner()
        epochs = 2 if a.quick else a.epochs

        # Phase 3 - the two models
        tb = self.train("tweenbit", "palette", epochs, [])
        rgb = self.train("rgb_unet", "rgb", epochs, [])
        models = [f"tweenbit={tb}", f"rgb_unet={rgb}"]
        both = [tb, rgb]

        # Phase 3/4 - evaluation
        cmd = ["--models", *models, "--out", self.results, "--workers", a.workers,
               "--max-items", 300 if a.quick else 4000]
        if not a.quick and not a.no_flow:
            cmd += ["--with-flow"]
        self.step("evaluate", self.results / "summary.csv", both, "tweenbit.evaluate", cmd)

        # Phase 4 - critic, figures, GIFs, quiz
        cmd = ["--models", *models, "--out", self.results, "--workers", a.workers]
        if a.quick:
            cmd += ["--epochs", 1, "--max-train", 500, "--max-test", 300]
        self.step("critic", self.results / "critic.json", both, "tweenbit.critic", cmd)
        self.step("figures", self.results / "figures" / "quiz.html", both, "tweenbit.viz",
                  ["--models", *models, "--out", self.results / "figures"])

        # Phase 4 - ablations (optional)
        if a.ablations:
            abl = [f"tweenbit={tb}"]
            paths = [tb]
            for name, flags in ABLATIONS.items():
                p = self.train(name, "palette", 2 if a.quick else a.ablation_epochs, flags)
                abl.append(f"{name}={p}")
                paths.append(p)
            self.step("evaluate ablations", self.results / "ablations" / "summary.csv", paths, "tweenbit.evaluate",
                      ["--models", *abl, "--splits", "test", "ood", "--out", self.results / "ablations",
                       "--workers", a.workers, "--max-items", 300 if a.quick else 4000])

        # web app weights (never from a quick test)
        if not a.quick and not a.status and tb.exists() and rgb.exists():
            Path("models").mkdir(exist_ok=True)
            for src, dst in ((tb, "models/tweenbit.pt"), (rgb, "models/rgb_unet.pt")):
                if a.force or not newer(Path(dst), src):
                    shutil.copy2(src, dst)
                    print(f"\n=== copied {src} -> {dst} (the web app now uses your trained model)")
        self.summary()

    # ------------------------------------------------------------------ output
    def device_banner(self) -> None:
        import torch

        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}  |  PyTorch {torch.__version__}")
        else:
            print(f"!!  No GPU visible to PyTorch ({torch.__version__}): this will run on the CPU.")
            if not self.a.quick:
                print("!!  A full run on the CPU takes many hours. Press Ctrl+C now and run the setup script again,\n"
                      "!!  or test with --quick. Continuing in 15 seconds...")
                time.sleep(15)

    def summary(self) -> None:
        print("\n" + "=" * 72)
        for name, status, secs in self.report:
            took = f"{secs / 60:6.1f} min" if secs else ""
            print(f"  {name:<22} {status:<28} {took}")
        for name in ["tweenbit", "rgb_unet", *ABLATIONS]:
            hist = self.runs / name / "history.json"
            if hist.exists():
                h = json.loads(hist.read_text())
                if h:
                    best = max(h, key=lambda r: r["val_acc_moving"])
                    print(f"  {name:<14} {len(h):>2} epochs | best val acc_moving {best['val_acc_moving']:.3f} "
                          f"(epoch {best['epoch']}) | macro-F1 {best['val_macro_f1']:.3f}")
        table = self.results / "summary.csv"
        if table.exists():
            rows = list(csv.DictReader(open(table, newline="", encoding="utf-8")))
            if rows and {"split", "method", "acc_moving"} <= set(rows[0]):
                print(f"\n  {table}:")
                for r in rows:
                    f1 = r.get("macro_f1", "")
                    print(f"    {r['split']:<5} {r['method']:<12} acc_moving {float(r['acc_moving']):.3f}"
                          + (f"  macro-F1 {float(f1):.3f}" if f1 else ""))
        if not self.a.status:
            print(f"\n  Results: {self.results}   Training runs: {self.runs}   Logs: {self.logs}")
            if self.a.quick:
                print("  This was the quick test (tiny settings, saved under quick/). For the real run, drop --quick.")
        print("=" * 72)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny smoke test, saved under quick/ (never touches real results)")
    ap.add_argument("--ablations", action="store_true", help="also train and evaluate the two ablations")
    ap.add_argument("--status", action="store_true", help="show what is finished and what is left, then exit")
    ap.add_argument("--force", action="store_true", help="redo every step from scratch, even finished ones")
    ap.add_argument("--no-flow", action="store_true", help="skip the RAFT optical-flow baseline (needs a download)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--ablation-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64, help="use 32 if you get 'CUDA out of memory'")
    ap.add_argument("--workers", type=int, default=2, help="use 0 if you get worker/pickle/spawn errors")
    Runner(ap.parse_args(argv)).main()


if __name__ == "__main__":
    main()
