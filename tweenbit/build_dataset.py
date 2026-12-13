"""Phase 2: download the LPC art and build the Tween-Bit dataset.

    python -m tweenbit.build_dataset --download            # fetch ULPC art (pinned commit, ~35 MB)
    python -m tweenbit.build_dataset                       # build data/tweenbit/*.npz

Output (data/tweenbit/):
    train.npz / val.npz / test.npz / ood.npz
        frames  uint8 [N, 64, 64, 4]   every frame of every sequence, RGBA
        parts   uint8 [N, 64, 64]      which layer is on top (0=bg, 1=body, 2=head, 3=hair, 4=clothes, 5=legs, 6=shoes)
        seq     int32 [S, 6]            (start, length, anim_id, dir_id, char_id, loops)
    characters.json   what every character is made of (items, colours, split)
    stats.json        numbers for your Phase 2 report
    preview_<split>.png  contact sheet so you can eyeball the data
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from . import lpc

ANIM_NAMES = list(lpc.ANIMATIONS)
DIR_NAMES = lpc.DIRECTIONS
NEEDED_TOP = ("body/bodies", "head/heads", "hair", "torso/clothes", "legs", "feet")


def download(dest: Path):
    """Sparse, blob-less fetch of only the sheets we need, at a pinned commit."""
    dest = Path(dest)
    if (dest / "sheet_definitions").exists():
        print(f"[download] {dest} already exists - skipping")
        return
    dest.mkdir(parents=True, exist_ok=True)

    def git(*args, **kw):
        print("  $ git", " ".join(args))
        return subprocess.run(["git", "-c", "gc.auto=0", *args], cwd=dest, check=True, **kw)

    git("init", "-q")
    git("remote", "add", "origin", lpc.ULPC_REPO)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", lpc.ULPC_COMMIT)
    names = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "FETCH_HEAD"],
        cwd=dest, check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    patterns = ["/sheet_definitions/", "/palette_definitions/", "/CREDITS.csv", "/LICENSE", "/README.md"]
    for p in names:
        if not (p.startswith("spritesheets/") and p.endswith(".png")):
            continue
        rel = p[len("spritesheets/"):]
        if not rel.startswith(NEEDED_TOP):
            continue
        parts = p.split("/")
        stem, parent = parts[-1][:-4], parts[-2]
        if stem in lpc.ANIMATIONS or parent in lpc.ANIMATIONS:
            patterns.append("/" + p)
    git("sparse-checkout", "init", "--no-cone")
    git("sparse-checkout", "set", "--no-cone", "--stdin", input="\n".join(patterns), text=True)
    git("checkout", "-q", "FETCH_HEAD")
    n = sum(1 for _ in (dest / "spritesheets").rglob("*.png"))
    print(f"[download] done: {n} sprite sheets in {dest}")


def build_split(cat, name, n_chars, seed, pool, ood_heads, char_offset, max_tries=50):
    rng = random.Random(seed)
    frames, parts, seq, chars = [], [], [], []
    cursor = 0
    cid = char_offset
    tries = 0
    while len(chars) < n_chars and tries < n_chars * max_tries:
        tries += 1
        ch = lpc.random_character(cat, rng, pool, ood_heads=ood_heads)
        if ch is None:
            continue
        got_any = False
        for ai, anim in enumerate(ANIM_NAMES):
            out = lpc.render(cat, ch, anim)
            if out is None:
                continue
            rgba, pm = out
            for direction, fr, pr in lpc.slice_sheet(rgba, pm, anim):
                frames.append(fr)
                parts.append(pr)
                seq.append((cursor, len(fr), ai, DIR_NAMES.index(direction), cid, int(lpc.ANIMATIONS[anim])))
                cursor += len(fr)
                got_any = True
        if got_any:
            d = ch.describe()
            d.update(id=cid, split=name)
            chars.append(d)
            cid += 1
    return (
        np.concatenate(frames).astype(np.uint8),
        np.concatenate(parts).astype(np.uint8),
        np.array(seq, dtype=np.int32),
        chars,
    )


def contact_sheet(frames, seq, path, n_seq=12, scale=2):
    rows = []
    idx = np.linspace(0, len(seq) - 1, n_seq).astype(int)
    width = max(int(seq[i, 1]) for i in idx)
    for i in idx:
        s, L = int(seq[i, 0]), int(seq[i, 1])
        row = np.zeros((64, 64 * width, 4), np.uint8)
        for t in range(L):
            row[:, t * 64:(t + 1) * 64] = frames[s + t]
        rows.append(row)
    img = np.concatenate(rows, 0)
    bg = np.full_like(img, 205)
    bg[..., 3] = 255
    out = Image.alpha_composite(Image.fromarray(bg), Image.fromarray(img))
    out = out.resize((out.width * scale, out.height * scale), Image.NEAREST)
    out.save(path)


def triplet_count(seq, gaps=(1, 2)):
    n = 0
    for _, L, _, _, _, loops in seq.tolist():
        for g in gaps:
            n += L if loops else max(0, L - 2 * g)
    return int(n)


def split_stats(frames, parts, seq, chars):
    anim_counts = Counter(ANIM_NAMES[a] for a in seq[:, 2].tolist())
    # palette sizes and moving-pixel share for gap-1 triplets (sampled)
    rng = np.random.default_rng(0)
    pal_sizes, moving = [], []
    for k in rng.choice(len(seq), size=min(400, len(seq)), replace=False):
        s, L = int(seq[k, 0]), int(seq[k, 1])
        if L < 3:
            continue
        i = int(rng.integers(1, L - 1))
        a, b, c = frames[s + i - 1], frames[s + i], frames[s + i + 1]
        cols = np.unique(np.concatenate([a.reshape(-1, 4), c.reshape(-1, 4)]), axis=0)
        pal_sizes.append(len(cols))
        mv = np.any(a != c, -1) | np.any(a != b, -1) | np.any(b != c, -1)
        moving.append(float(mv.mean()))
    import hashlib
    return {
        "frames_sha1": hashlib.sha1(frames.tobytes()).hexdigest()[:16],
        "characters": len(chars),
        "sequences": int(len(seq)),
        "frames": int(len(frames)),
        "triplets_gap1_and_gap2": triplet_count(seq),
        "sequences_per_animation": dict(anim_counts),
        "body_types": dict(Counter(c["body_type"] for c in chars)),
        "palette_size_mean": float(np.mean(pal_sizes)),
        "palette_size_max": int(np.max(pal_sizes)),
        "moving_pixel_share_mean": float(np.mean(moving)),
        "opaque_pixel_share": float((frames[..., 3] > 0).mean()),
        "part_pixel_share": {
            lpc.PARTS[i]: float(v) for i, v in enumerate(np.bincount(parts.reshape(-1), minlength=len(lpc.PARTS)) / parts.size)
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ulpc", default="data/ulpc", help="where the LPC art lives / goes")
    ap.add_argument("--out", default="data/tweenbit")
    ap.add_argument("--download", action="store_true", help="download the LPC art first")
    ap.add_argument("--train", type=int, default=300, help="number of training characters")
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--test", type=int, default=40)
    ap.add_argument("--ood", type=int, default=40)
    ap.add_argument("--holdout", type=float, default=0.2, help="share of item styles reserved for the OOD split")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    ulpc = Path(args.ulpc)
    if args.download:
        download(ulpc)
    cat = lpc.ULPCCatalog(ulpc)
    ind_pool, ood_pool = lpc.item_pools(cat, args.holdout)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    plan = [
        ("train", args.train, args.seed + 1, ind_pool, False),
        ("val", args.val, args.seed + 2, ind_pool, False),
        ("test", args.test, args.seed + 3, ind_pool, False),
        ("ood", args.ood, args.seed + 4, ood_pool, True),
    ]
    all_chars, stats = [], {
        "ulpc_commit": lpc.ULPC_COMMIT,
        "seed": args.seed,
        "item_pool_sizes": {"in_distribution": len(ind_pool), "ood": len(ood_pool)},
        "splits": {},
    }
    offset = 0
    for name, n, seed, pool, ood_heads in plan:
        t = time.time()
        frames, parts, seq, chars = build_split(cat, name, n, seed, pool, ood_heads, offset)
        offset += len(chars) + 1000
        np.savez_compressed(out / f"{name}.npz", frames=frames, parts=parts, seq=seq)
        contact_sheet(frames, seq, out / f"preview_{name}.png")
        stats["splits"][name] = split_stats(frames, parts, seq, chars)
        all_chars += chars
        print(f"[{name}] {len(chars)} characters, {len(seq)} sequences, {len(frames)} frames "
              f"({time.time() - t:.0f}s)")
    (out / "characters.json").write_text(json.dumps(all_chars, indent=1))
    stats["anim_names"] = ANIM_NAMES
    stats["dir_names"] = DIR_NAMES
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    credits = ulpc / "CREDITS.csv"
    if credits.exists():
        (out / "CREDITS.csv").write_bytes(credits.read_bytes())
    print(json.dumps({k: v["triplets_gap1_and_gap2"] for k, v in stats["splits"].items()}, indent=1))
    print(f"Saved to {out}/  (see stats.json for your Phase 2 report)")


if __name__ == "__main__":
    sys.exit(main())
