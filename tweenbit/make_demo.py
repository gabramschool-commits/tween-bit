"""Build the small sprite set the web app ships with (app/demo_sprites.npz, ~2 MB).

    python -m tweenbit.make_demo

Takes a handful of characters from the TEST split (seen item styles, unseen characters) and the
OOD split (unseen styles + monster heads), keeps the "left" and "down" facing rows, and stores
them with readable labels. The app never needs the full dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_split


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tweenbit")
    ap.add_argument("--out", default="app/demo_sprites.npz")
    ap.add_argument("--test-chars", type=int, default=12)
    ap.add_argument("--ood-chars", type=int, default=8)
    ap.add_argument("--dirs", type=int, nargs="+", default=[1, 2], help="0=up 1=left 2=down 3=right")
    args = ap.parse_args(argv)

    root = Path(args.data)
    stats = json.loads((root / "stats.json").read_text())
    chars = {c["id"]: c for c in json.loads((root / "characters.json").read_text())}
    frames, seq, labels = [], [], []
    cursor = 0
    for split, n in (("test", args.test_chars), ("ood", args.ood_chars)):
        d = load_split(root, split)
        ids = sorted(set(d["seq"][:, 4].tolist()))[:n]
        for cid in ids:
            ch = chars.get(cid, {})
            items = ch.get("items", {})
            def short(part):
                key = items.get(part, {}).get("item", "")
                words = [w.rstrip("0123456789") for w in key.split(":", 1)[-1].split("_")]
                words = [w for w in words if w and w not in {"hair", "torso", "clothes", "legs", "feet",
                                                              "shoes", "head", "heads", "human"}]
                return " ".join(words) or "?"
            extra = f", {short('head')} head" if split == "ood" else ""
            label = (f"{'Test' if split == 'test' else 'Unseen style'} #{len(labels) + 1}: "
                     f"{ch.get('body_type', '?')}{extra}, {short('hair')} hair, {short('clothes')}")
            li = len(labels)
            labels.append(label)
            for s, L, anim, direction, c, loops in d["seq"].tolist():
                if c != cid or direction not in args.dirs:
                    continue
                frames.append(d["frames"][s:s + L])
                seq.append((cursor, L, anim, direction, li, loops))
                cursor += L
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        frames=np.concatenate(frames).astype(np.uint8),
        seq=np.array(seq, np.int32),
        labels=np.array(labels),
        anim_names=np.array(stats["anim_names"]),
        dir_names=np.array(stats["dir_names"]),
    )
    print(f"[demo] {len(labels)} characters, {len(seq)} sequences, {cursor} frames -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
