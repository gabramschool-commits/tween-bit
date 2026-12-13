"""Metrics for in-betweening.

Why not plain pixel accuracy? ~78% of every frame is transparent background that never moves,
so even "do nothing" scores very high. We therefore report everything on MOVING pixels
(pixels that differ somewhere between prev, middle and next) as the headline numbers.

    acc_moving    exact-colour accuracy on moving pixels           (headline metric)
    acc_all       exact-colour accuracy on all pixels              (for reference)
    macro_f1      F1 over body parts on moving pixels, averaged     (rubric: F1)
    confusion     7x7 confusion matrix true part vs predicted part (rubric: confusion matrix)
    sil_iou       IoU of the character silhouette on moving pixels (shape correctness)
    oracle        share of moving pixels whose colour exists in the keyframes
                  (the best any palette method could do)
"""
from __future__ import annotations

import numpy as np
import torch

from .lpc import PARTS
from .models import slots_to_rgba

N_PARTS = len(PARTS)


class Meter:
    def __init__(self, anim_names=None):
        self.anim_names = anim_names
        self.c = dict(n_all=0, ok_all=0, n_mov=0, ok_mov=0, novel_mov=0, inter=0, union=0)
        self.conf = np.zeros((N_PARTS, N_PARTS), np.int64)
        self.by_anim = {}
        self.by_gap = {}

    @torch.no_grad()
    def update(self, slots, batch):
        pred = slots_to_rgba(slots, batch)
        p8 = torch.round(pred * 255).to(torch.int16)
        t8 = torch.round(batch["mid"] * 255).to(torch.int16)
        ok = (p8 == t8).all(1)  # B,H,W
        mov = batch["moving"]
        self.c["n_all"] += ok.numel()
        self.c["ok_all"] += int(ok.sum())
        self.c["n_mov"] += int(mov.sum())
        self.c["ok_mov"] += int((ok & mov).sum())
        self.c["novel_mov"] += int((batch["novel"] & mov).sum())
        pa, ta = p8[:, 3] > 0, t8[:, 3] > 0
        self.c["inter"] += int((pa & ta & mov).sum())
        self.c["union"] += int(((pa | ta) & mov).sum())
        pred_part = torch.gather(batch["pal_part"], 1, slots.flatten(1)).view_as(slots)
        tp, pp = batch["true_part"][mov].cpu().numpy(), pred_part[mov].cpu().numpy()
        np.add.at(self.conf, (tp, pp), 1)
        for key, store in (("anim", self.by_anim), ("gap", self.by_gap)):
            vals = batch[key].cpu().numpy()
            okm = (ok & mov).flatten(1).sum(1).cpu().numpy()
            nm = mov.flatten(1).sum(1).cpu().numpy()
            for v, a, b in zip(vals, okm, nm):
                s = store.setdefault(int(v), [0, 0])
                s[0] += int(a)
                s[1] += int(b)

    def summary(self):
        c = self.c
        conf = self.conf
        tp = np.diag(conf).astype(float)
        prec = tp / np.maximum(conf.sum(0), 1)
        rec = tp / np.maximum(conf.sum(1), 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        present = conf.sum(1) > 0
        name = lambda a: self.anim_names[a] if self.anim_names else str(a)
        return {
            "acc_moving": c["ok_mov"] / max(c["n_mov"], 1),
            "acc_all": c["ok_all"] / max(c["n_all"], 1),
            "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
            "f1_per_part": {PARTS[i]: float(f1[i]) for i in range(N_PARTS) if present[i]},
            "sil_iou": c["inter"] / max(c["union"], 1),
            "oracle": 1 - c["novel_mov"] / max(c["n_mov"], 1),
            "moving_share": c["n_mov"] / max(c["n_all"], 1),
            "acc_moving_by_anim": {name(k): v[0] / max(v[1], 1) for k, v in sorted(self.by_anim.items())},
            "acc_moving_by_gap": {f"gap{k}": v[0] / max(v[1], 1) for k, v in sorted(self.by_gap.items())},
            "confusion": conf.tolist(),
        }
