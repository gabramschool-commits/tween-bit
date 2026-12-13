"""Reading user pixel art into the 64x64 RGBA cells the model expects, and back again.

Used by the web app. Rules (same as user_sprites.py):
  * no alpha channel  -> the top-left pixel colour is treated as background
  * alpha is snapped to fully transparent / fully opaque (pixel art)
  * frames bigger than 64 px are shrunk by a whole-number factor when possible
    (e.g. a 128x128 export of 64x64 art), otherwise cropped
  * smaller frames are placed bottom-centre on the 64x64 canvas
A Placement remembers where the art went, so a generated frame can be cut back out
at the original size.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

CELL = 64


@dataclass
class Placement:
    factor: int  # how much the art was shrunk (1 = not at all)
    y0: int
    x0: int
    h: int  # size on the 64x64 canvas
    w: int


def read_rgba(file) -> np.ndarray:
    """Open an image (path or file-like) as uint8 RGBA with binary alpha."""
    im = Image.open(file)
    if getattr(im, "n_frames", 1) > 1:
        im.seek(0)
    has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
    arr = np.array(im.convert("RGBA"))
    if not has_alpha:
        bg = arr[0, 0, :3].copy()
        arr[np.all(arr[..., :3] == bg, -1), 3] = 0
    arr[..., 3] = np.where(arr[..., 3] > 127, 255, 0).astype(np.uint8)
    arr[arr[..., 3] == 0] = 0
    return arr


def fit_cell(fr: np.ndarray) -> tuple[np.ndarray, Placement]:
    """Put one frame on a 64x64 transparent canvas."""
    h, w = fr.shape[:2]
    factor = 1
    if h > CELL or w > CELL:
        f = max(int(np.ceil(h / CELL)), int(np.ceil(w / CELL)))
        if h % f == 0 and w % f == 0:
            fr, factor = fr[::f, ::f], f
        else:  # keep the bottom-centre 64x64
            fr = fr[max(0, h - CELL):, max(0, (w - CELL) // 2):][:CELL, :CELL]
        h, w = fr.shape[:2]
    out = np.zeros((CELL, CELL, 4), np.uint8)
    y0, x0 = CELL - h, (CELL - w) // 2
    out[y0:y0 + h, x0:x0 + w] = fr
    return out, Placement(factor, y0, x0, h, w)


def unfit(cell: np.ndarray, p: Placement) -> np.ndarray:
    """Cut a 64x64 frame back to the user's original frame size."""
    fr = cell[p.y0:p.y0 + p.h, p.x0:p.x0 + p.w]
    if p.factor > 1:
        fr = fr.repeat(p.factor, 0).repeat(p.factor, 1)
    return fr


def split_strip(arr: np.ndarray, frame_w: int | None = None, frame_h: int | None = None) -> list[np.ndarray]:
    """Cut a sprite strip/sheet into frames (row by row). Default: square frames as tall as the image."""
    fh = frame_h or (frame_w if frame_w else arr.shape[0])
    fw = frame_w or fh
    frames = []
    for r in range(arr.shape[0] // fh):
        for c in range(arr.shape[1] // fw):
            f = arr[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw]
            if f[..., 3].any():
                frames.append(f)
    return frames


def parts_of(cell: np.ndarray) -> np.ndarray:
    """Unknown body parts for user art: opaque = 1, transparent = 0."""
    return (cell[..., 3] > 0).astype(np.uint8)


def on_background(rgba: np.ndarray, scale: int = 6, bg: str = "checker") -> Image.Image:
    """Upscale with nearest-neighbour onto a checkerboard / solid background (RGB PIL image)."""
    h, w = rgba.shape[:2]
    big = rgba.repeat(scale, 0).repeat(scale, 1).astype(np.float32)
    if bg == "checker":
        yy, xx = np.mgrid[0:h * scale, 0:w * scale]
        tile = max(scale * 4, 8)
        check = ((yy // tile + xx // tile) % 2).astype(np.float32)
        base = np.where(check[..., None] > 0, 236.0, 214.0) * np.ones(3, np.float32)
    else:
        colour = {"white": 255.0, "grey": 205.0, "dark": 40.0}.get(bg, 205.0)
        base = np.full((h * scale, w * scale, 3), colour, np.float32)
    a = big[..., 3:4] / 255.0
    out = big[..., :3] * a + base * (1 - a)
    return Image.fromarray(out.round().astype(np.uint8), "RGB")


def to_gif(frames_rgba: list[np.ndarray], ms: int = 160, scale: int = 6, bg: str = "checker") -> bytes:
    import io

    ims = [on_background(f, scale, bg) for f in frames_rgba]
    buf = io.BytesIO()
    ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:], duration=ms, loop=0, disposal=2)
    return buf.getvalue()


def to_png(rgba: np.ndarray, scale: int = 1) -> bytes:
    import io

    im = Image.fromarray(rgba.repeat(scale, 0).repeat(scale, 1), "RGBA")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def sheet(frames_rgba: list[np.ndarray]) -> np.ndarray:
    """Frames side by side (a sprite strip)."""
    return np.concatenate(frames_rgba, 1)
