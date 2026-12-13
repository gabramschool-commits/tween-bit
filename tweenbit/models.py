"""Models: a small U-Net backbone with two possible output heads, plus the critic.

TweenBit (palette head)  - classifies every pixel into one of the keyframes' palette slots
RGB U-Net (rgb head)     - regresses RGBA directly (the "normal" approach, snapped to the palette afterwards)
Critic                   - looks at (prev, middle, next) and says real or generated
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
    )


class UNet(nn.Module):
    """64x64 -> 8x8 encoder/decoder with skip connections. Returns per-pixel features."""

    def __init__(self, in_ch=8, base=32, depth=3):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]  # e.g. 32, 64, 128, 256
        self.inc = block(in_ch, chs[0])
        self.down = nn.ModuleList([block(chs[i], chs[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([block(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.out_ch = chs[0]

    def forward(self, x):
        skips = [self.inc(x)]
        h = skips[0]
        for d in self.down:
            h = d(F.max_pool2d(h, 2))
            skips.append(h)
        h = skips.pop()
        for up, dec in zip(self.up, self.dec):
            h = up(h)
            h = dec(torch.cat([h, skips.pop()], 1))
        return h


class TweenNet(nn.Module):
    """U-Net + output head.

    head="palette": per-pixel logits over palette slots.
        logit[k] = <pixel_feature, colour_embedding[k]> + w_prev*[k == prev colour] + w_next*[k == next colour]
        The two "copy" terms give the model an easy way to keep static pixels unchanged.
    head="rgb": per-pixel RGBA in 0..1.
    """

    def __init__(self, head="palette", base=32, depth=3, emb=32, copy_prior=True):
        super().__init__()
        self.head = head
        self.backbone = UNet(in_ch=8, base=base, depth=depth)
        c = self.backbone.out_ch
        if head == "palette":
            self.pix = nn.Conv2d(c, emb, 1)
            self.col = nn.Sequential(nn.Linear(4 + 3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, emb))
            # ablation switch: copy_prior=False removes the "keep the keyframe colour" shortcut
            self.copy_prev = nn.Parameter(torch.tensor(1.0), requires_grad=copy_prior)
            self.copy_next = nn.Parameter(torch.tensor(1.0), requires_grad=copy_prior)
            if not copy_prior:
                self.copy_prev.data.zero_()
                self.copy_next.data.zero_()
            self.emb = emb
        elif head == "rgb":
            self.out = nn.Conv2d(c, 4, 1)
        else:
            raise ValueError(head)

    def forward(self, batch):
        x = torch.cat([batch["prev"], batch["next"]], 1)
        h = self.backbone(x)
        if self.head == "rgb":
            return torch.sigmoid(self.out(h))
        f = self.pix(h)  # B,E,H,W
        g = self.col(torch.cat([batch["pal_rgba"], batch["pal_feat"]], -1))  # B,K,E
        logits = torch.einsum("behw,bke->bkhw", f, g) / self.emb ** 0.5
        K = g.shape[1]
        # copy bonus: + w_prev at the slot of each pixel's previous-frame colour (same for next).
        # scatter_add instead of one_hot keeps memory small (no B x K x H x W int64 tensors).
        for w, key in ((self.copy_prev, "prev_idx"), (self.copy_next, "next_idx")):
            idx = batch[key].unsqueeze(1)
            logits = logits.scatter_add(1, idx, w.to(logits.dtype).expand(idx.shape))
        slots = torch.arange(K, device=logits.device)[None, :]
        valid = slots < batch["pal_n"][:, None]
        return logits.masked_fill(~valid[:, :, None, None], -1e4)


@torch.no_grad()
def predict_slots(model, batch):
    """Run any TweenNet and return the chosen palette slot per pixel (B,H,W)."""
    out = model(batch)
    if model.head == "palette":
        return out.argmax(1)
    return snap_to_palette(out, batch)


def snap_to_palette(rgba, batch):
    """rgba: B,4,H,W in 0..1 -> nearest palette slot (B,H,W). Alpha < 0.5 -> transparent (slot 0)."""
    pal = batch["pal_rgba"]  # B,K,4
    B, K, _ = pal.shape
    d = ((rgba[:, None, :3] - pal[:, :, :3, None, None]) ** 2).sum(2)  # B,K,H,W
    slots = torch.arange(K, device=rgba.device)[None, :]
    invalid = (slots >= batch["pal_n"][:, None]) | (slots == 0)
    d = d.masked_fill(invalid[:, :, None, None], 1e9)
    idx = d.argmin(1)
    return torch.where(rgba[:, 3] < 0.5, torch.zeros_like(idx), idx)


def slots_to_rgba(slots, batch):
    """Palette slots (B,H,W) -> RGBA image (B,4,H,W)."""
    pal = batch["pal_rgba"]  # B,K,4
    out = torch.gather(pal, 1, slots.flatten(1)[..., None].expand(-1, -1, 4))  # B,HW,4
    return out.view(*slots.shape, 4).permute(0, 3, 1, 2)


class Critic(nn.Module):
    """Real-or-Tween judge: sees prev | candidate middle | next -> logit (real = 1).

    It also gets |middle - prev| and |middle - next| as extra channels, and pools with both
    max and mean, so a few wrong pixels are not averaged away.
    """

    def __init__(self, base=32):
        super().__init__()
        act = lambda: nn.LeakyReLU(0.2)
        self.features = nn.Sequential(
            nn.Conv2d(20, base, 3, padding=1), act(),
            nn.Conv2d(base, base, 3, padding=1), act(),
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1), act(),
            nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1), act(),
            nn.Conv2d(base * 4, base * 4, 4, stride=2, padding=1), act(),
        )
        self.head = nn.Linear(base * 8, 1)

    def forward(self, prev, mid, nxt):
        x = torch.cat([prev, mid, nxt, (mid - prev).abs(), (mid - nxt).abs()], 1)
        h = self.features(x)
        h = torch.cat([h.amax((2, 3)), h.mean((2, 3))], 1)
        return self.head(h).squeeze(1)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
