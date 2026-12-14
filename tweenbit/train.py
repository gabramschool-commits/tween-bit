"""Phase 3/4: train an in-betweening model.

    python -m tweenbit.train --head palette --out runs/tweenbit          # the proposed model
    python -m tweenbit.train --head rgb     --out runs/rgb_unet          # RGB-regression comparison

Outputs in --out: best.pt, last.pt, config.json, history.json, curves.png
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import TripletDataset
from .metrics import Meter
from .models import TweenNet, count_params, predict_slots


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_dev(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def loss_fn(model, out, batch, moving_weight):
    w = 1.0 + moving_weight * batch["moving"].float()
    if model.head == "palette":
        per_px = F.cross_entropy(out, batch["label"], reduction="none")
    else:
        per_px = (out - batch["mid"]).abs().mean(1)
    return (per_px * w).sum() / w.sum()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_model(model, loader, device, moving_weight, anim_names=None, max_batches=None):
    model.eval()
    meter, tot, n = Meter(anim_names), 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = to_dev(batch, device)
        out = model(batch)
        tot += float(loss_fn(model, out, batch, moving_weight))
        n += 1
        slots = out.argmax(1) if model.head == "palette" else predict_slots(model, batch)
        meter.update(slots, batch)
    return tot / max(n, 1), meter.summary()


def plot_curves(hist, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in hist], "o-", label="train")
    ax[0].plot(ep, [h["val_loss"] for h in hist], "s-", label="validation")
    ax[0].set_xlabel("epoch"), ax[0].set_ylabel("loss"), ax[0].set_title("Loss"), ax[0].legend()
    ax[1].plot(ep, [h["val_acc_moving"] for h in hist], "o-", label="accuracy (moving px)")
    ax[1].plot(ep, [h["val_macro_f1"] for h in hist], "s-", label="macro-F1 (parts)")
    ax[1].set_xlabel("epoch"), ax[1].set_ylim(0, 1), ax[1].set_title("Validation"), ax[1].legend()
    from matplotlib.ticker import MaxNLocator

    for a in ax:
        a.grid(alpha=0.3)
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tweenbit")
    ap.add_argument("--out", default="runs/tweenbit")
    ap.add_argument("--head", choices=["palette", "rgb"], default="palette")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=32, help="U-Net width (channels in the first block)")
    ap.add_argument("--depth", type=int, default=3, help="number of down-sampling steps")
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--no-copy", action="store_true", help="ablation: remove the copy-prior from the palette head")
    ap.add_argument("--moving-weight", type=float, default=4.0, help="extra loss weight on moving pixels")
    ap.add_argument("--max-train", type=int, default=None, help="cap #training triplets (quick runs)")
    ap.add_argument("--max-val", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="start from these weights (a best.pt) instead of random - fine-tuning")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from OUT/last.pt (same settings); does nothing if already finished")
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((Path(args.data) / "stats.json").read_text())
    anim_names = stats["anim_names"]

    train_ds = TripletDataset(args.data, "train", tuple(args.gaps), args.max_train, seed=args.seed)
    val_ds = TripletDataset(args.data, "val", tuple(args.gaps), args.max_val, seed=1)
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, batch_size=args.batch * 2, shuffle=False, **kw)

    model = TweenNet(head=args.head, base=args.base, depth=args.depth, copy_prior=not args.no_copy).to(device)
    if args.init:
        init = torch.load(args.init, map_location=device, weights_only=False)
        model.load_state_dict(init["model"])
        print(f"[train] initialised from {args.init}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cfg = vars(args) | {"device": str(device), "params": count_params(model),
                        "train_triplets": len(train_ds), "val_triplets": len(val_ds)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[train] head={args.head} params={cfg['params']:,} device={device} "
          f"train={len(train_ds):,} val={len(val_ds):,} triplets, {len(train_dl)} steps/epoch")

    hist, best, start = [], -1.0, 1
    last = out / "last.pt"
    if args.resume and last.exists():
        prev = torch.load(last, map_location=device, weights_only=False)
        state = prev.get("train_state")
        same = state is not None and all(prev["config"].get(k) == cfg[k] for k in
                                         ("head", "base", "depth", "epochs", "batch", "lr", "no_copy",
                                          "moving_weight", "max_train", "gaps"))
        if not same:
            print("[train] --resume: last.pt is from different settings or an older version; starting fresh")
        else:
            model.load_state_dict(prev["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            scaler.load_state_dict(state["scaler"])
            hist, best, start = state["hist"], state["best"], prev["epoch"] + 1
            if start > args.epochs:
                print(f"[train] already finished ({args.epochs} epochs, best val acc_moving = {best:.4f}). "
                      f"Nothing to do.")
                return
            print(f"[train] resuming at epoch {start}/{args.epochs} (best so far {best:.4f})")
    for epoch in range(start, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for step, batch in enumerate(train_dl):
            batch = to_dev(batch, device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outp = model(batch)
            loss = loss_fn(model, outp.float(), batch, args.moving_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach())
            n += 1
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {loss.item():.4f}", flush=True)
        val_loss, s = evaluate_model(model, val_dl, device, args.moving_weight, anim_names)
        rec = {"epoch": epoch, "train_loss": tot / max(n, 1), "val_loss": val_loss,
               "val_acc_moving": s["acc_moving"], "val_macro_f1": s["macro_f1"],
               "val_acc_all": s["acc_all"], "lr": sched.get_last_lr()[0], "seconds": time.time() - t0}
        hist.append(rec)
        print(f"[epoch {epoch}/{args.epochs}] train {rec['train_loss']:.4f} | val {val_loss:.4f} | "
              f"acc_moving {s['acc_moving']:.3f} | macroF1 {s['macro_f1']:.3f} | {rec['seconds']:.0f}s", flush=True)
        ckpt = {"model": model.state_dict(), "config": cfg, "epoch": epoch, "val": s}
        if s["acc_moving"] > best:
            best = s["acc_moving"]
            torch.save(ckpt, out / "best.pt")
        state = {"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                 "hist": hist, "best": best}
        torch.save(ckpt | {"train_state": state}, out / "last.tmp")
        (out / "last.tmp").replace(out / "last.pt")  # atomic: a crash never leaves a half-written last.pt
        (out / "history.json").write_text(json.dumps(hist, indent=2))
        plot_curves(hist, out / "curves.png")
    print(f"[train] done. best val acc_moving = {best:.4f}. Files in {out}/")


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = TweenNet(head=cfg["head"], base=cfg["base"], depth=cfg["depth"],
                     copy_prior=not cfg.get("no_copy", False)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


if __name__ == "__main__":
    main()
