"""Compose random LPC characters from the Universal LPC Spritesheet Character Generator.

The ULPC repo stores every clothing item / body part as its own sprite sheet, one PNG per
animation, already laid out in the standard LPC grid (64x64 cells, 4 rows = up/left/down/right).
This module reads the repo's `sheet_definitions/*.json`, picks one item per layer, recolors it
with the repo's own palettes, and alpha-composites everything in z-order.

Besides the RGBA image we also keep a *part map*: for every pixel, which layer (body, head,
hair, clothes, legs, shoes) is on top. That gives us free semantic labels for the confusion
matrix later on.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

# Repo pinned to a fixed commit so every group member regenerates the exact same dataset.
ULPC_REPO = "https://github.com/liberatedpixelcup/Universal-LPC-Spritesheet-Character-Generator"
ULPC_COMMIT = "86a3719ee4a7e2e9fb27c7c152e29a741d3e930a"

CELL = 64
DIRECTIONS = ["up", "left", "down", "right"]

# Animations we use. (name of the png file in the repo, whether the cycle loops)
ANIMATIONS = {
    "walk": True,
    "run": True,
    "slash": False,
    "thrust": False,
    "spellcast": False,
    "shoot": False,
    "hurt": False,
    "jump": False,
}

# Part ids used for the part maps / confusion matrix.
PARTS = ["background", "body", "head", "hair", "clothes", "legs", "shoes"]
PART_ID = {p: i for i, p in enumerate(PARTS)}

# type_name in sheet_definitions -> our part name
LAYER_TYPES = {
    "body": "body",
    "head": "head",
    "hair": "hair",
    "clothes": "clothes",
    "legs": "legs",
    "shoes": "shoes",
}

BODY_TYPES = ["male", "female", "teen"]  # "muscular" has almost no clothing sheets

# Skin palettes considered "natural". Fantasy skins are allowed for non-human heads.
NATURAL_SKINS = ["light", "amber", "olive", "taupe", "bronze", "brown", "black"]


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


@dataclass
class Item:
    """One selectable sprite item (e.g. 'Longsleeve', 'Ponytail')."""

    name: str
    part: str  # body/head/hair/clothes/legs/shoes
    def_file: str
    layers: list  # list of dicts: {"zPos": int, "<bodytype>": "path/"}
    animations: list
    variants: list | None = None
    recolors: list = field(default_factory=list)  # list of {"material", "base", "source"}
    match_body_color: bool = False
    tags: list = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.part}:{Path(self.def_file).stem}"


class ULPCCatalog:
    """Index of the ULPC repo: items, palettes and which files exist."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.sheet_root = self.root / "spritesheets"
        if not (self.root / "sheet_definitions").exists():
            raise FileNotFoundError(
                f"{self.root} does not look like the ULPC repo (no sheet_definitions/). "
                "Run `python -m tweenbit.build_dataset --download` first."
            )
        self.palettes = self._load_palettes()
        self.items: dict[str, list[Item]] = {p: [] for p in LAYER_TYPES.values()}
        self._load_items()

    # ------------------------------------------------------------------ palettes
    def _load_palettes(self) -> dict:
        pal = {}
        pdir = self.root / "palette_definitions"
        for material_dir in pdir.iterdir():
            if not material_dir.is_dir() or material_dir.name == "all":
                continue
            m = material_dir.name
            meta = json.loads((material_dir / f"meta_{m}.json").read_text())
            entry = {"base": meta.get("base"), "ulpc": {}, "lpcr": {}}
            for flavour in ("ulpc", "lpcr"):
                f = material_dir / f"{m}_{flavour}.json"
                if f.exists():
                    entry[flavour] = {
                        k: [hex_to_rgb(c) for c in v]
                        for k, v in json.loads(f.read_text()).items()
                    }
            pal[m] = entry
        return pal

    def palette(self, material: str, name: str):
        """Look up a palette by name, accepting 'ulpc.x', 'lpcr.x' or bare 'x'."""
        if material not in self.palettes or name is None:
            return None
        entry = self.palettes[material]
        if "." in name:
            flavour, bare = name.split(".", 1)
            return entry.get(flavour, {}).get(bare)
        return entry["ulpc"].get(name) or entry["lpcr"].get(name)

    def target_palettes(self, material: str) -> list[str]:
        return list(self.palettes.get(material, {}).get("ulpc", {}).keys())

    # ------------------------------------------------------------------ items
    def _load_items(self):
        for f in sorted((self.root / "sheet_definitions").rglob("*.json")):
            if f.name.startswith("meta"):
                continue
            d = json.loads(f.read_text())
            part = LAYER_TYPES.get(d.get("type_name"))
            if part is None:
                continue
            rec = d.get("recolors")
            if isinstance(rec, dict) and "color_1" in rec:
                recolors = [rec[k] for k in sorted(rec) if k.startswith("color_")]
            elif isinstance(rec, dict) and rec.get("material"):
                recolors = [rec]
            else:
                recolors = []
            layers = [v for k, v in sorted(d.items()) if k.startswith("layer_")]
            if not layers:
                continue
            item = Item(
                name=d.get("name", f.stem),
                part=part,
                def_file=str(f.relative_to(self.root)),
                layers=layers,
                animations=d.get("animations", []),
                variants=d.get("variants"),
                recolors=recolors,
                match_body_color=bool(d.get("match_body_color")),
                tags=d.get("tags", []),
            )
            if part == "body" and f.stem != "body":
                continue  # skip skeleton / zombie bodies
            self.items[part].append(item)

    def sheet_path(self, item: Item, layer: dict, body_type: str, anim: str, variant: str | None):
        rel = layer.get(body_type)
        if rel is None:
            return None
        if item.variants:
            p = self.sheet_root / rel / anim / f"{variant}.png"
        else:
            p = self.sheet_root / rel / f"{anim}.png"
        return p if p.exists() else None

    def supports(self, item: Item, body_type: str, anim: str) -> bool:
        variant = item.variants[0] if item.variants else None
        paths = [self.sheet_path(item, L, body_type, anim, variant) for L in item.layers]
        # at least the first layer must exist; optional extra layers may be missing
        return paths[0] is not None

    def candidates(self, part: str, body_type: str, anim: str = "walk", pool: set | None = None):
        out = []
        for it in self.items[part]:
            if pool is not None and it.key not in pool:
                continue
            if self.supports(it, body_type, anim):
                out.append(it)
        return out


def is_human_head(item: Item) -> bool:
    return "/human/" in json.dumps(item.layers)


def stable_fraction(key: str) -> float:
    """Deterministic pseudo-random number in [0,1) from a string (for item hold-out)."""
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def item_pools(cat: ULPCCatalog, holdout_frac: float = 0.2):
    """Split items into an in-distribution pool and an out-of-distribution (OOD) pool.

    - hair, clothes, legs, shoes: ~holdout_frac of item *styles* go to OOD only
    - heads: human heads are in-distribution; all non-human heads (orc, wolf, lizard...) are OOD
    - body is shared (there is only one body definition)
    """
    ind, ood = set(), set()
    for part, items in cat.items.items():
        for it in items:
            if part == "body":
                ind.add(it.key)
                ood.add(it.key)
            elif part == "head":
                (ind if is_human_head(it) else ood).add(it.key)
            else:
                (ood if stable_fraction(it.key) < holdout_frac else ind).add(it.key)
    return ind, ood


@dataclass
class Character:
    body_type: str
    picks: dict  # part -> (Item, variant, target palette name)
    skin: str

    def describe(self) -> dict:
        return {
            "body_type": self.body_type,
            "skin": self.skin,
            "items": {
                p: {"item": it.key, "variant": var, "palette": pal}
                for p, (it, var, pal) in self.picks.items()
            },
        }


def random_character(cat: ULPCCatalog, rng: random.Random, pool: set, ood_heads: bool = False,
                     required_anims=("walk",)) -> Character | None:
    body_type = rng.choice(BODY_TYPES)
    picks = {}
    for part in ["body", "head", "hair", "clothes", "legs", "shoes"]:
        cands = [
            it for it in cat.candidates(part, body_type, "walk", pool)
            if all(cat.supports(it, body_type, a) for a in required_anims)
        ]
        if part == "head":
            cands = [c for c in cands if (not is_human_head(c)) == ood_heads]
        if not cands:
            return None
        it = rng.choice(cands)
        variant = rng.choice(it.variants) if it.variants else None
        pal = []  # one target palette per recolor slot (None = use skin colour)
        for i, spec in enumerate(it.recolors):
            skin_slot = spec.get("material") == "body" and (it.match_body_color or part == "body" or i == 0)
            options = cat.target_palettes(spec.get("material"))
            pal.append(None if skin_slot or not options else rng.choice(options))
        picks[part] = (it, variant, pal)
    skins = NATURAL_SKINS if not ood_heads else cat.target_palettes("body")
    skin = rng.choice(skins)
    return Character(body_type, picks, skin)


def _recolor(arr: np.ndarray, src, dst) -> np.ndarray:
    """Exact colour swap src[i] -> dst[i] on an RGBA uint8 array (pixel-art safe)."""
    if src is None or dst is None:
        return arr
    out = arr.copy()
    rgb = arr[..., :3]
    for s, d in zip(src, dst):
        m = np.all(rgb == np.array(s, dtype=np.uint8), axis=-1) & (arr[..., 3] > 0)
        out[m, :3] = d
    return out


def render(cat: ULPCCatalog, ch: Character, anim: str):
    """Return (rgba uint8 [H,W,4], parts uint8 [H,W]) for one animation sheet, or None."""
    layers = []  # (zPos, part, array)
    for part, (it, variant, pal) in ch.picks.items():
        if not cat.supports(it, ch.body_type, anim):
            return None
        for L in it.layers:
            p = cat.sheet_path(it, L, ch.body_type, anim, variant)
            if p is None:
                continue
            arr = np.array(Image.open(p).convert("RGBA"))
            for spec, target in zip(it.recolors, pal):
                mat = spec.get("material")
                if spec.get("source"):
                    src = [hex_to_rgb(c) for c in spec["source"]]
                else:
                    src = cat.palette(mat, spec.get("base") or cat.palettes.get(mat, {}).get("base"))
                dst = cat.palette("body", ch.skin) if target is None else cat.palette(mat, target)
                if src is not None and dst is not None and len(src) == len(dst):
                    arr = _recolor(arr, src, dst)
            layers.append((L.get("zPos", 0), PART_ID[part], arr))
    if not layers:
        return None
    H = max(a.shape[0] for _, _, a in layers)
    W = max(a.shape[1] for _, _, a in layers)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    parts = np.zeros((H, W), np.uint8)
    for z, pid, arr in sorted(layers, key=lambda t: t[0]):
        if arr.shape[0] != H or arr.shape[1] != W:
            return None  # mismatched sheet sizes: skip this animation
        canvas = Image.alpha_composite(canvas, Image.fromarray(arr))
        parts[arr[..., 3] > 127] = pid
    rgba = np.array(canvas)
    # pixel art: make alpha binary so "transparent" is a single colour
    rgba[rgba[..., 3] <= 127] = 0
    rgba[..., 3] = np.where(rgba[..., 3] > 127, 255, 0)
    parts[rgba[..., 3] == 0] = PART_ID["background"]
    return rgba, parts


def slice_sheet(rgba: np.ndarray, parts: np.ndarray, anim: str):
    """Cut a sheet into sequences: yields (direction, frames[T,64,64,4], parts[T,64,64])."""
    rows = rgba.shape[0] // CELL
    cols = rgba.shape[1] // CELL
    for r in range(rows):
        direction = DIRECTIONS[r] if rows == 4 else "down"
        fr = np.stack([rgba[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] for c in range(cols)])
        pr = np.stack([parts[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] for c in range(cols)])
        # drop trailing empty cells
        keep = fr[..., 3].reshape(cols, -1).max(1) > 0
        if keep.sum() < 3:
            continue
        last = int(np.nonzero(keep)[0].max()) + 1
        fr, pr = fr[:last], pr[:last]
        if anim == "walk" and fr.shape[0] == 9:
            fr, pr = fr[1:], pr[1:]  # frame 0 of the LPC walk is the standing pose, not part of the cycle
        yield direction, fr, pr
