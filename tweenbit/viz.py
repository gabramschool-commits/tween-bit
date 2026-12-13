"""Phase 4/5: pictures for the report and the presentation.

    python -m tweenbit.viz --models tweenbit=runs/tweenbit/best.pt rgb_unet=runs/rgb_unet/best.pt

Writes to --out (default results/figures/):
    samples_<split>.png      prev | real | each method | next | error map  (report figure)
    loop_<split>_<k>.gif     a full animation where every other frame was drawn by the model
    quiz.html                "Real or Tween?" game for the live presentation (self-contained, open in any browser)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import TripletDataset, collate, load_split, make_item, to_tensors
from .evaluate import build_methods
from .models import slots_to_rgba
from .train import pick_device, to_dev

BG = (205, 205, 205, 255)


def on_bg(rgba: np.ndarray, scale=4, bg=BG) -> Image.Image:
    im = Image.fromarray(rgba.astype(np.uint8), "RGBA")
    base = Image.new("RGBA", im.size, bg)
    out = Image.alpha_composite(base, im).convert("RGB")
    return out.resize((im.width * scale, im.height * scale), Image.NEAREST)


def tensor_to_rgba(t):
    return (t.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


@torch.no_grad()
def predict_rgba(methods, batch, device):
    return {n: slots_to_rgba(fn(batch).to(device), batch) for n, fn in methods.items()}


def samples_figure(ds, methods, device, path, n=8, scale=3, seed=0, focus="tweenbit"):
    rng = np.random.default_rng(seed)
    # prefer triplets with plenty of motion
    cand = rng.choice(len(ds), size=min(400, len(ds)), replace=False)
    moving = [(ds.get_numpy(int(i))["moving"].mean(), int(i)) for i in cand]
    picks = [i for _, i in sorted(moving, reverse=True)[: n * 3]]
    picks = sorted(rng.choice(picks, size=min(n, len(picks)), replace=False).tolist())
    batch = to_dev(collate([ds[i] for i in picks]), device)
    preds = predict_rgba(methods, batch, device)
    focus = focus if focus in preds else list(preds)[-1]
    cols = ["prev", "REAL"] + list(preds) + ["next", f"errors ({focus})"]
    cell = 64 * scale
    W, H = cell * len(cols), cell * len(picks) + 22
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for j, c in enumerate(cols):
        d.text((j * cell + 4, 4), c, fill=(0, 0, 0))
    for r in range(len(picks)):
        imgs = [tensor_to_rgba(batch["prev"][r]), tensor_to_rgba(batch["mid"][r])]
        imgs += [tensor_to_rgba(preds[m][r]) for m in preds]
        imgs += [tensor_to_rgba(batch["next"][r])]
        real, mine = imgs[1].astype(int), tensor_to_rgba(preds[focus][r]).astype(int)
        err = np.any(real != mine, -1)
        emap = real.copy()
        emap[..., :3] = (emap[..., :3] * 0.35).astype(int)
        emap[..., 3] = np.maximum(emap[..., 3], 60)
        emap[err] = [230, 30, 30, 255]
        imgs.append(emap.astype(np.uint8))
        for j, im in enumerate(imgs):
            sheet.paste(on_bg(im, scale), (j * cell, 22 + r * cell))
    sheet.save(path)
    return path


@torch.no_grad()
def tween_sequence(frames, parts, fn, device, loops=True):
    """Replace every odd frame of a sequence with the method's in-between of its neighbours."""
    T = len(frames)
    out = frames.copy()
    items, where = [], []
    for t in range(1, T, 2):
        if t + 1 >= T and not loops:
            continue
        a, c = (t - 1) % T, (t + 1) % T
        items.append(to_tensors(make_item(frames[a], frames[t], frames[c], parts[a], parts[t], parts[c])))
        where.append(t)
    if not items:
        return out
    batch = to_dev(collate(items), device)
    rgba = slots_to_rgba(fn(batch).to(device), batch)
    for k, t in enumerate(where):
        out[t] = tensor_to_rgba(rgba[k])
    return out


def loop_gif(data_root, split, methods, device, path, seq_index, scale=4, ms=110):
    d = load_split(data_root, split)
    s, L, anim, _dir, _c, loops = d["seq"][seq_index].tolist()
    fr, pr = d["frames"][s:s + L], d["parts"][s:s + L]
    panels = {"original": fr}
    for name, fn in methods.items():
        panels[name] = tween_sequence(fr, pr, fn, device, bool(loops))
    gif_frames = []
    for t in range(L):
        row = Image.new("RGB", (64 * scale * len(panels), 64 * scale + 18), (255, 255, 255))
        dr = ImageDraw.Draw(row)
        for j, (name, seqf) in enumerate(panels.items()):
            row.paste(on_bg(seqf[t], scale), (j * 64 * scale, 18))
            tag = name + ("  [generated]" if (t % 2 == 1 and name != "original") else "")
            dr.text((j * 64 * scale + 4, 3), tag, fill=(0, 0, 0))
        gif_frames.append(row)
    gif_frames[0].save(path, save_all=True, append_images=gif_frames[1:], duration=ms, loop=0)
    return path


def _gif_b64(frames_rgba, scale=5, ms=170):
    ims = [on_bg(f, scale) for f in frames_rgba]
    buf = io.BytesIO()
    ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:], duration=ms, loop=0)
    return base64.b64encode(buf.getvalue()).decode()


@torch.no_grad()
def make_quiz(ds, fn, device, path, rounds=10, seed=0, title="Real or Tween?"):
    rng = random.Random(seed)
    order = list(range(len(ds)))
    rng.shuffle(order)
    qs = []
    for i in order:
        x = ds.get_numpy(i)
        if x["moving"].mean() < 0.06:
            continue
        batch = to_dev(collate([to_tensors(x)]), device)
        fake = tensor_to_rgba(slots_to_rgba(fn(batch).to(device), batch)[0])
        if np.array_equal(fake, x["mid"]):
            continue  # identical - no point asking
        real_loop = [x["prev"], x["mid"], x["next"], x["mid"]]
        fake_loop = [x["prev"], fake, x["next"], fake]
        real_first = rng.random() < 0.5
        A, B = (real_loop, fake_loop) if real_first else (fake_loop, real_loop)
        qs.append({"a": _gif_b64(A), "b": _gif_b64(B), "real": "A" if real_first else "B"})
        if len(qs) >= rounds:
            break
    html = QUIZ_HTML.replace("__TITLE__", title).replace("__DATA__", json.dumps(qs))
    Path(path).write_text(html)
    return path


QUIZ_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#16161d;color:#f2f2f2;margin:0;text-align:center}
h1{margin:18px 0 4px;font-size:34px;letter-spacing:1px}
.sub{opacity:.75;margin-bottom:14px}
.row{display:flex;gap:28px;justify-content:center;flex-wrap:wrap}
.card{background:#22222c;border-radius:14px;padding:12px;border:3px solid transparent;cursor:pointer}
.card img{image-rendering:pixelated;width:320px;height:320px;display:block;border-radius:8px}
.card .lbl{font-size:28px;font-weight:700;margin-top:6px}
.card.real{border-color:#3ecf6e}.card.fake{border-color:#e5484d}
button{font-size:18px;padding:10px 22px;margin:14px 8px;border-radius:10px;border:0;cursor:pointer;background:#5b5bd6;color:#fff}
#score{font-size:20px;margin-top:6px}#msg{font-size:22px;min-height:30px;margin-top:10px}
</style></head><body>
<h1>__TITLE__</h1>
<div class="sub">One middle frame was drawn by a human artist. The other was drawn by a neural network. Which one is REAL?</div>
<div id="score"></div>
<div class="row">
 <div class="card" id="A" onclick="pick('A')"><img id="ia"><div class="lbl">A</div></div>
 <div class="card" id="B" onclick="pick('B')"><img id="ib"><div class="lbl">B</div></div>
</div>
<div id="msg"></div>
<button onclick="next()">Next round &rarr;</button>
<script>
const Q = __DATA__; let i = 0, score = 0, answered = false;
function show(){ if(i>=Q.length){document.querySelector('.row').innerHTML='<h2>Done! Audience score: '+score+' / '+Q.length+'</h2><p>Chance level is '+(Q.length/2)+'. Near chance = the model fooled you.</p>';document.getElementById('msg').textContent='';return;}
 document.getElementById('ia').src='data:image/gif;base64,'+Q[i].a; document.getElementById('ib').src='data:image/gif;base64,'+Q[i].b;
 for(const k of ['A','B']) document.getElementById(k).className='card';
 document.getElementById('msg').textContent=''; answered=false;
 document.getElementById('score').textContent='Round '+(i+1)+' of '+Q.length+'  ·  score '+score; }
function pick(k){ if(answered) return; answered=true; const r=Q[i].real;
 document.getElementById(r).classList.add('real'); document.getElementById(r==='A'?'B':'A').classList.add('fake');
 if(k===r){score++;document.getElementById('msg').textContent='Correct - '+r+' was the real frame.';}
 else{document.getElementById('msg').textContent='Fooled! '+r+' was the real frame.';}
 document.getElementById('score').textContent='Round '+(i+1)+' of '+Q.length+'  ·  score '+score; }
function next(){ i++; show(); }
show();
</script></body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tweenbit")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--models", nargs="*", help="name=path/to/best.pt")
    ap.add_argument("--with-flow", action="store_true")
    ap.add_argument("--quiz-model", default=None, help="which method to use in quiz.html (default: first model)")
    ap.add_argument("--splits", nargs="+", default=["test", "ood"])
    ap.add_argument("--quiz-split", default="test", help="split used for quiz.html (ood = harder)")
    ap.add_argument("--quiz-rounds", type=int, default=10)
    ap.add_argument("--gifs", type=int, default=3, help="loop GIFs per split")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    methods = build_methods(args, device)
    model_names = [s.split("=", 1)[0] for s in (args.models or [])]
    focus = args.quiz_model or (model_names[0] if model_names else "blend")
    stats = json.loads((Path(args.data) / "stats.json").read_text())
    for split in args.splits:
        if not (Path(args.data) / f"{split}.npz").exists():
            continue
        ds = TripletDataset(args.data, split, gaps=(1,))
        print("[viz]", samples_figure(ds, methods, device, out / f"samples_{split}.png", focus=focus))
        seq = load_split(args.data, split)["seq"]
        names = stats["anim_names"]
        wanted = ["walk", "slash", "spellcast", "run", "thrust"]
        chosen = []
        for w in wanted:
            hits = [k for k in range(len(seq)) if seq[k, 2] < len(names) and names[seq[k, 2]] == w and seq[k, 3] in (1, 2)]
            if hits:
                chosen.append(hits[len(hits) // 2])
        if not chosen:  # e.g. the user split
            chosen = list(range(min(args.gifs, len(seq))))
        for k, si in enumerate(chosen[: args.gifs]):
            print("[viz]", loop_gif(args.data, split, methods, device, out / f"loop_{split}_{k}.gif", si))
    qds = TripletDataset(args.data, args.quiz_split, gaps=(1,))
    print("[viz]", make_quiz(qds, methods[focus], device, out / "quiz.html", rounds=args.quiz_rounds))


if __name__ == "__main__":
    main()
