"""Phase 4: the "Real or Tween?" critic.

A small CNN is shown (prev, candidate middle, next) and must say whether the middle frame is
the real artist-drawn one or a generated one. It is trained on the VALIDATION split (real
middles vs. middles produced by every method) and tested on the TEST split.

    python -m tweenbit.critic --models tweenbit=runs/tweenbit/best.pt rgb_unet=runs/rgb_unet/best.pt

Reading the result: for each method we report the DETECTION RATE = share of its frames the
critic flags as fake. Lower is better for the generator; ~0% means the critic is fooled.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import TripletDataset
from .evaluate import build_methods
from .models import Critic, slots_to_rgba
from .train import pick_device, seed_everything, to_dev


@torch.no_grad()
def fakes_for(methods, batch, device):
    return {name: slots_to_rgba(fn(batch).to(device), batch) for name, fn in methods.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tweenbit")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="*", help="name=path/to/best.pt")
    ap.add_argument("--with-flow", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--max-test", type=int, default=3000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)

    seed_everything(0)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    methods = build_methods(args, device)
    names = list(methods)

    tr = DataLoader(TripletDataset(args.data, "val", max_items=args.max_train, seed=7),
                    batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    te = DataLoader(TripletDataset(args.data, "test", max_items=args.max_test, seed=8),
                    batch_size=args.batch, shuffle=False, num_workers=args.workers)
    critic = Critic().to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    hist = []
    for ep in range(1, args.epochs + 1):
        critic.train()
        tot, n = 0.0, 0
        for batch in tr:
            batch = to_dev(batch, device)
            fakes = fakes_for(methods, batch, device)
            B = batch["mid"].shape[0]
            # each sample: real middle, plus one fake from a random method
            pick = torch.randint(len(names), (B,), device=device)
            fake = torch.stack([fakes[names[int(k)]][i] for i, k in enumerate(pick)])
            prev = torch.cat([batch["prev"], batch["prev"]])
            nxt = torch.cat([batch["next"], batch["next"]])
            mid = torch.cat([batch["mid"], fake])
            y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])
            loss = F.binary_cross_entropy_with_logits(critic(prev, mid, nxt), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            n += 1
        hist.append(tot / max(n, 1))
        print(f"[critic] epoch {ep}: loss {hist[-1]:.4f}", flush=True)

    critic.eval()
    real_ok, real_n = 0, 0
    detected = {k: 0 for k in names}
    seen = {k: 0 for k in names}
    with torch.no_grad():
        for batch in te:
            batch = to_dev(batch, device)
            p = torch.sigmoid(critic(batch["prev"], batch["mid"], batch["next"]))
            real_ok += int((p > 0.5).sum())
            real_n += len(p)
            for name, fake in fakes_for(methods, batch, device).items():
                same = (torch.round(fake * 255) == torch.round(batch["mid"] * 255)).flatten(1).all(1)
                pf = torch.sigmoid(critic(batch["prev"], fake, batch["next"]))
                # a fake identical to the real frame cannot be "detected"; count it as fooling the critic
                detected[name] += int(((pf <= 0.5) & ~same).sum())
                seen[name] += len(pf)
    res = {
        "real_accepted": real_ok / max(real_n, 1),
        "detection_rate": {k: detected[k] / max(seen[k], 1) for k in names},
        "fool_rate": {k: 1 - detected[k] / max(seen[k], 1) for k in names},
        "train_loss": hist,
        "note": "trained on val split (real vs. all methods), tested on test split",
    }
    # 2x2 confusion matrix for each method: rows true (real, fake), cols predicted (real, fake)
    res["confusion"] = {
        k: [[real_ok, real_n - real_ok], [seen[k] - detected[k], detected[k]]] for k in names
    }
    (out / "critic.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({"real_accepted": res["real_accepted"], "detection_rate": res["detection_rate"]}, indent=2))
    plot(res, out / "critic.png")


def plot(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(res["detection_rate"])
    vals = [res["detection_rate"][n] for n in names]
    fig, ax = plt.subplots(figsize=(1.4 * len(names) + 2.5, 3.6))
    bars = ax.bar(names, vals, color="#c0504d")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
    ax.axhline(0.5, ls="--", c="gray", lw=1)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("caught as fake (lower = more convincing)")
    ax.set_title(f"Real-or-Tween critic (real frames accepted: {res['real_accepted']:.0%})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
