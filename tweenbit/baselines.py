"""Non-learned / pretrained baselines. Every method returns palette slots (B,H,W).

copy_prev   just repeat the previous frame                  ("do nothing" floor)
blend       average prev and next, snap to nearest palette colour
flow        pretrained RAFT optical flow (torchvision), warp both keyframes halfway,
            blend, snap. This stands in for "off-the-shelf video frame interpolation".
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import snap_to_palette


def copy_prev(batch):
    return batch["prev_idx"]


def blend(batch):
    return snap_to_palette((batch["prev"] + batch["next"]) / 2, batch)


class FlowBaseline:
    """Optical-flow interpolation with torchvision's pretrained RAFT-small."""

    def __init__(self, device="cpu", scale=4):
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        self.model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval().to(device)
        self.device = device
        self.scale = scale

    def _rgb(self, rgba):
        # composite on mid-grey, upscale (RAFT needs bigger images), map to [-1, 1]
        rgb = rgba[:, :3] * rgba[:, 3:] + 0.5 * (1 - rgba[:, 3:])
        rgb = F.interpolate(rgb, scale_factor=self.scale, mode="nearest")
        return rgb * 2 - 1

    @staticmethod
    def _warp(img, flow):
        B, _, H, W = img.shape
        yy, xx = torch.meshgrid(torch.arange(H, device=img.device), torch.arange(W, device=img.device), indexing="ij")
        gx = (xx[None] + flow[:, 0]) / (W - 1) * 2 - 1
        gy = (yy[None] + flow[:, 1]) / (H - 1) * 2 - 1
        return F.grid_sample(img, torch.stack([gx, gy], -1), mode="nearest", padding_mode="border", align_corners=True)

    @torch.no_grad()
    def __call__(self, batch):
        p, n = batch["prev"].to(self.device), batch["next"].to(self.device)
        a, b = self._rgb(p), self._rgb(n)
        f_pn = self.model(a, b)[-1]
        f_np = self.model(b, a)[-1]
        f_pn = F.avg_pool2d(f_pn, self.scale) / self.scale
        f_np = F.avg_pool2d(f_np, self.scale) / self.scale
        # mid(x) ~ prev(x - f_pn/2) ~ next(x - f_np/2)
        w1 = self._warp(p, -0.5 * f_pn)
        w2 = self._warp(n, -0.5 * f_np)
        mid = (w1 + w2) / 2
        return snap_to_palette(mid, {k: v.to(self.device) for k, v in batch.items() if k in ("pal_rgba", "pal_n")})


def get_baselines(with_flow=False, device="cpu"):
    methods = {"copy_prev": copy_prev, "blend": blend}
    if with_flow:
        try:
            methods["flow_raft"] = FlowBaseline(device=device)
        except Exception as e:  # no internet / old torchvision
            print(f"[baselines] RAFT flow baseline unavailable: {e}")
    return methods
