"""Import YOUR OWN hand-drawn sprites as an extra test split ("user").

Draw 3+ frame animations (walk, attack, idle bob, anything) and export each one as a
horizontal PNG strip: frame 1 | frame 2 | frame 3 | ...  with a transparent background.

    python -m tweenbit.user_sprites --src my_sprites/                  # square frames, size = strip height
    python -m tweenbit.user_sprites --src my_sprites/ --frame-width 48 --frame-height 64 --loop

Rules:
  * frames smaller than 64x64 are padded (centred horizontally, feet at the bottom);
    larger frames are downscaled by an integer factor if possible, otherwise cropped.
  * no alpha channel? The top-left pixel colour is treated as the background.
  * semi-transparent pixels are snapped to fully opaque/transparent (pixel art).
Creates data/tweenbit/user.npz, which evaluate.py / viz.py pick up automatically.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .build_dataset import ANIM_NAMES, contact_sheet

CELL = 64


def to_cell(fr: np.ndarray) -> np.ndarray:
    h, w = fr.shape[:2]
    if h > CELL or w > CELL:
        f = max(int(np.ceil(h / CELL)), int(np.ceil(w / CELL)))
        if h % f == 0 and w % f == 0:
            fr = fr[::f, ::f]
        else:
            fr = fr[max(0, h - CELL):, max(0, (w - CELL) // 2):][:CELL, :CELL]
        h, w = fr.shape[:2]
    out = np.zeros((CELL, CELL, 4), np.uint8)
    y0, x0 = CELL - h, (CELL - w) // 2
    out[y0:y0 + h, x0:x0 + w] = fr
    return out


def load_strip(path, fw, fh):
    im = Image.open(path)
    has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
    arr = np.array(im.convert("RGBA"))
    if not has_alpha:
        bg = arr[0, 0, :3]
        arr[np.all(arr[..., :3] == bg, -1), 3] = 0
    arr[..., 3] = np.where(arr[..., 3] > 127, 255, 0)
    arr[arr[..., 3] == 0] = 0
    if fw is None:  # one-row strip of square frames
        fw = fh = arr.shape[0]
    fh = fh or fw
    cols, rows = arr.shape[1] // fw, arr.shape[0] // fh
    seqs = []
    for r in range(rows):
        frames = [to_cell(arr[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw]) for c in range(cols)]
        frames = [f for f in frames if f[..., 3].any()]
        if len(frames) >= 3:
            seqs.append(np.stack(frames))
    return seqs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder of PNG strips")
    ap.add_argument("--out", default="data/tweenbit")
    ap.add_argument("--frame-width", type=int, default=None, help="default: square frames as tall as the strip")
    ap.add_argument("--frame-height", type=int, default=None)
    ap.add_argument("--loop", action="store_true", help="the animations are looping cycles")
    args = ap.parse_args(argv)
    fh = args.frame_height

    frames, parts, seq, cursor = [], [], [], 0
    files = sorted(Path(args.src).glob("*.png"))
    for cid, f in enumerate(files):
        for s in load_strip(f, args.frame_width, fh):
            frames.append(s)
            p = (s[..., 3] > 0).astype(np.uint8)  # unknown parts: everything opaque = "body"
            parts.append(p)
            seq.append((cursor, len(s), len(ANIM_NAMES), 2, 10_000 + cid, int(args.loop)))
            cursor += len(s)
        print(f"  {f.name}: ok")
    if not frames:
        raise SystemExit("No usable strips found (need >= 3 non-empty frames per row).")
    frames, parts, seq = np.concatenate(frames), np.concatenate(parts), np.array(seq, np.int32)
    out = Path(args.out)
    np.savez_compressed(out / "user.npz", frames=frames, parts=parts, seq=seq)
    contact_sheet(frames, seq, out / "preview_user.png", n_seq=min(12, len(seq)))
    print(f"[user] {len(seq)} sequences, {len(frames)} frames -> {out / 'user.npz'}")


if __name__ == "__main__":
    main()
