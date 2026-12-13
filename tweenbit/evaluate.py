"""Phase 3/4: evaluate baselines and trained models on the test, OOD and (optional) user splits.

    python -m tweenbit.evaluate                                   # baselines only
    python -m tweenbit.evaluate --models tweenbit=runs/tweenbit/best.pt rgb_unet=runs/rgb_unet/best.pt --with-flow

Writes to --out (default results/):
    summary.csv                one row per (method, split) - paste into your report
    metrics_<split>.json       everything, including per-animation accuracy and confusion matrices
    confusion_<method>_<split>.png
    compare_<split>.png        bar chart of all methods
    by_anim_<split>.png        accuracy per animation type
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .baselines import get_baselines
from .data import TripletDataset
from .lpc import PARTS
from .metrics import Meter
from .models import predict_slots
from .train import load_model, pick_device, to_dev


def available_splits(data, wanted):
    return [s for s in wanted if (Path(data) / f"{s}.npz").exists()]


def build_methods(args, device):
    methods = dict(get_baselines(with_flow=args.with_flow, device=device))
    for spec in args.models or []:
        name, path = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        model, _ = load_model(path, device)
        methods[name] = (lambda m: (lambda batch: predict_slots(m, batch)))(model)
    return methods


@torch.no_grad()
def run(methods, loader, device, anim_names):
    meters = {name: Meter(anim_names) for name in methods}
    for batch in loader:
        batch = to_dev(batch, device)
        for name, fn in methods.items():
            meters[name].update(fn(batch).to(device), batch)
    return {name: m.summary() for name, m in meters.items()}


def plot_confusion(conf, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conf = np.array(conf, float)
    keep = conf.sum(1) > 0
    labels = [p for p, k in zip(PARTS, keep) if k]
    conf = conf[keep][:, keep]
    norm = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("predicted part"), ax.set_ylabel("true part")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_compare(res, split, path, keys=("acc_moving", "macro_f1", "sil_iou")):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(res)
    x = np.arange(len(names))
    w = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 3, 3.8))
    for i, k in enumerate(keys):
        vals = [res[n][k] for n in names]
        bars = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=k)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Method comparison on '{split}' (moving pixels)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_by_anim(res, split, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(res)
    anims = list(next(iter(res.values()))["acc_moving_by_anim"])
    x = np.arange(len(anims))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(1.1 * len(anims) + 3, 3.8))
    for i, n in enumerate(names):
        ax.bar(x + i * w - 0.4 + w / 2, [res[n]["acc_moving_by_anim"].get(a, 0) for a in anims], w, label=n)
    ax.set_xticks(x, anims)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy on moving pixels")
    ax.set_title(f"Per-animation accuracy ('{split}')")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tweenbit")
    ap.add_argument("--out", default="results")
    ap.add_argument("--splits", nargs="+", default=["test", "ood", "user"])
    ap.add_argument("--models", nargs="*", help="name=path/to/best.pt (any number)")
    ap.add_argument("--with-flow", action="store_true", help="also run the pretrained RAFT optical-flow baseline")
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--max-items", type=int, default=None, help="cap triplets per split (quick runs)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    anim_names = json.loads((Path(args.data) / "stats.json").read_text())["anim_names"] + ["user"]
    methods = build_methods(args, device)
    rows = []
    for split in available_splits(args.data, args.splits):
        ds = TripletDataset(args.data, split, tuple(args.gaps), args.max_items, seed=123)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)
        print(f"[eval] {split}: {len(ds):,} triplets, methods: {', '.join(methods)}")
        res = run(methods, dl, device, anim_names)
        (out / f"metrics_{split}.json").write_text(json.dumps(res, indent=2))
        for name, s in res.items():
            rows.append({"method": name, "split": split, "triplets": len(ds),
                         **{k: round(s[k], 4) for k in ("acc_moving", "acc_all", "macro_f1", "sil_iou", "oracle")}})
            print(f"   {name:>12}: acc_moving {s['acc_moving']:.4f}  macroF1 {s['macro_f1']:.4f}  "
                  f"silIoU {s['sil_iou']:.4f}  acc_all {s['acc_all']:.4f}")
            if split != "user":
                plot_confusion(s["confusion"], f"{name} - {split} (row-normalised)", out / f"confusion_{name}_{split}.png")
        plot_compare(res, split, out / f"compare_{split}.png")
        if split != "user":
            plot_by_anim(res, split, out / f"by_anim_{split}.png")
    if rows:
        with open(out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[eval] wrote {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
