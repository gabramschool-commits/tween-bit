"""Triplets, palettes and the PyTorch dataset.

A *triplet* is (previous frame, middle frame, next frame). The model sees the previous and
next frames and must draw the middle one.

    gap = 1 : frames (t-1, t, t+1)   -> the "easy" in-between
    gap = 2 : frames (t-2, t, t+2)   -> harder, bigger motion

Palette trick: for every triplet we collect the colours that appear in the two keyframes.
Slot 0 is always "transparent". The model then chooses one slot per pixel (a classification
problem), so it can never invent an off-palette colour.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .lpc import PARTS

K_MAX = 64  # maximum palette slots (LPC triplets use ~30)
N_PARTS = len(PARTS)


def load_split(root, split):
    """Load one npz split -> dict(frames, parts, seq)."""
    z = np.load(Path(root) / f"{split}.npz")
    return {"frames": z["frames"], "parts": z["parts"], "seq": z["seq"]}


def make_triplets(seq: np.ndarray, gaps=(1, 2)) -> np.ndarray:
    """Return int array [N, 6]: (i_prev, i_mid, i_next, gap, anim_id, seq_id)."""
    out = []
    for sid, (start, L, anim, _d, _c, loops) in enumerate(seq.tolist()):
        for g in gaps:
            if loops:
                for t in range(L):
                    out.append((start + (t - g) % L, start + t, start + (t + g) % L, g, anim, sid))
            else:
                for t in range(g, L - g):
                    out.append((start + t - g, start + t, start + t + g, g, anim, sid))
    return np.array(out, dtype=np.int64).reshape(-1, 6)


def _pack(rgba: np.ndarray) -> np.ndarray:
    """RGBA uint8 [...,4] -> uint32 code. Transparent pixels all map to 0."""
    r = rgba.astype(np.uint32)
    code = (r[..., 0] << 24) | (r[..., 1] << 16) | (r[..., 2] << 8) | r[..., 3]
    code[rgba[..., 3] == 0] = 0
    return code


def build_palette(prev: np.ndarray, nxt: np.ndarray, prev_parts=None, next_parts=None, k_max=K_MAX):
    """Palette from the two keyframes.

    Returns dict with
        codes   uint32 [K]   packed colours, codes[0] == 0 (transparent)
        rgba    float  [K,4] colours in 0..1
        feat    float  [K,3] (appears in prev, appears in next, log-frequency)
        part    int    [K]   majority part of each colour in the keyframes (for the confusion matrix)
        n       int          number of valid slots
    """
    cp, cn = _pack(prev).reshape(-1), _pack(nxt).reshape(-1)
    allc = np.concatenate([cp, cn])
    uniq, counts = np.unique(allc, return_counts=True)
    # transparent first, then by frequency (so the cap drops the rarest colours)
    nz = uniq != 0
    order = np.argsort(-counts[nz], kind="stable")
    colours = np.concatenate([[0], uniq[nz][order]])[:k_max].astype(np.uint32)
    freq = np.concatenate([[counts[~nz].sum() if (~nz).any() else 0], counts[nz][order]])[:k_max]
    n = len(colours)
    codes = np.zeros(k_max, np.uint32)
    codes[:n] = colours
    rgba = np.zeros((k_max, 4), np.float32)
    rgba[:n, 0] = (colours >> 24) & 255
    rgba[:n, 1] = (colours >> 16) & 255
    rgba[:n, 2] = (colours >> 8) & 255
    rgba[:n, 3] = colours & 255
    rgba /= 255.0
    feat = np.zeros((k_max, 3), np.float32)
    feat[:n, 0] = np.isin(colours, cp)
    feat[:n, 1] = np.isin(colours, cn)
    feat[:n, 2] = np.log1p(freq) / np.log1p(2 * prev.shape[0] * prev.shape[1])
    part = np.zeros(k_max, np.int64)
    if prev_parts is not None:
        allp = np.concatenate([prev_parts.reshape(-1), next_parts.reshape(-1)]).astype(np.int64)
        slot = lookup(colours, allc)
        ok = slot >= 0
        votes = np.zeros((k_max, N_PARTS), np.int64)
        np.add.at(votes, (slot[ok], allp[ok]), 1)
        part = votes.argmax(1)
    return {"codes": codes, "rgba": rgba, "feat": feat, "part": part, "n": n}


def lookup(palette_codes: np.ndarray, pixel_codes: np.ndarray) -> np.ndarray:
    """Slot index of each pixel code in the palette (-1 if absent)."""
    order = np.argsort(palette_codes)
    sorted_codes = palette_codes[order]
    pos = np.searchsorted(sorted_codes, pixel_codes)
    pos = np.clip(pos, 0, len(sorted_codes) - 1)
    found = sorted_codes[pos] == pixel_codes
    return np.where(found, order[pos], -1)


def nearest_slot(rgba01: np.ndarray, pal_rgba: np.ndarray, n: int) -> np.ndarray:
    """Snap colours (float 0..1, [...,4]) to the nearest palette slot. Alpha < .5 -> transparent."""
    flat = rgba01.reshape(-1, 4)
    d = ((flat[:, None, :3] - pal_rgba[None, 1:n, :3]) ** 2).sum(-1)
    idx = d.argmin(1) + 1 if n > 1 else np.zeros(len(flat), np.int64)
    idx = np.where(flat[:, 3] < 0.5, 0, idx)
    return idx.reshape(rgba01.shape[:-1])


class TripletDataset(Dataset):
    """PyTorch dataset of in-betweening triplets with per-triplet palettes."""

    def __init__(self, root, split, gaps=(1, 2), max_items=None, seed=0):
        d = load_split(root, split)
        self.frames, self.parts, self.seq = d["frames"], d["parts"], d["seq"]
        self.trip = make_triplets(self.seq, gaps)
        if max_items is not None and len(self.trip) > max_items:
            rng = np.random.default_rng(seed)
            self.trip = self.trip[np.sort(rng.choice(len(self.trip), max_items, replace=False))]
        self.split = split

    def __len__(self):
        return len(self.trip)

    def get_numpy(self, i):
        ip, im, inx, gap, anim, sid = self.trip[i]
        x = make_item(self.frames[ip], self.frames[im], self.frames[inx],
                      self.parts[ip], self.parts[im], self.parts[inx], gap, anim)
        x["index"] = int(i)
        return x

    def __getitem__(self, i):
        return to_tensors(self.get_numpy(i))


def make_item(a, b, c, pa, pb, pc, gap=1, anim=0):
    """Build one training example (numpy) from prev a, middle b, next c (+ their part maps)."""
    pal = build_palette(a, c, pa, pc)
    codes = pal["codes"][: pal["n"]]
    tgt = lookup(codes, _pack(b).reshape(-1)).reshape(b.shape[:2])
    novel = tgt < 0
    if novel.any():  # colour only exists in the middle frame: nearest reachable colour
        tgt[novel] = nearest_slot(b[novel][None].astype(np.float32) / 255, pal["rgba"], pal["n"])[0]
    prev_idx = lookup(codes, _pack(a).reshape(-1)).reshape(a.shape[:2])
    next_idx = lookup(codes, _pack(c).reshape(-1)).reshape(c.shape[:2])
    moving = np.any(a != c, -1) | np.any(a != b, -1) | np.any(b != c, -1)
    return dict(
        prev=a, mid=b, next=c, label=tgt, novel=novel, moving=moving,
        prev_idx=np.maximum(prev_idx, 0), next_idx=np.maximum(next_idx, 0),
        true_part=pb, pal=pal, gap=int(gap), anim=int(anim),
    )


def to_tensors(x):
    f = lambda im: torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1)
    return {
        "prev": f(x["prev"]),
        "next": f(x["next"]),
        "mid": f(x["mid"]),
        "label": torch.from_numpy(x["label"].astype(np.int64)),
        "novel": torch.from_numpy(x["novel"]),
        "moving": torch.from_numpy(x["moving"]),
        "prev_idx": torch.from_numpy(x["prev_idx"].astype(np.int64)),
        "next_idx": torch.from_numpy(x["next_idx"].astype(np.int64)),
        "true_part": torch.from_numpy(x["true_part"].astype(np.int64)),
        "pal_rgba": torch.from_numpy(x["pal"]["rgba"]),
        "pal_feat": torch.from_numpy(x["pal"]["feat"]),
        "pal_part": torch.from_numpy(x["pal"]["part"]),
        "pal_n": torch.tensor(x["pal"]["n"]),
        "gap": torch.tensor(x["gap"]),
        "anim": torch.tensor(x["anim"]),
    }


def collate(items):
    """Stack a list of to_tensors() dicts into a batch."""
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}
