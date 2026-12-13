"""Tween-Bit web demo (Streamlit).

Run locally:   streamlit run app/streamlit_app.py
Deploys to:    Hugging Face Spaces (Docker, see Dockerfile) and Streamlit Community Cloud
               (main file path: app/streamlit_app.py).

The app loads models/tweenbit.pt (and models/rgb_unet.pt if present). Replace them with your
own trained checkpoints (runs/tweenbit/best.pt, runs/rgb_unet/best.pt) to show your results.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from tweenbit.baselines import blend, copy_prev  # noqa: E402
from tweenbit.data import collate, make_item, to_tensors  # noqa: E402
from tweenbit.models import TweenNet, predict_slots, slots_to_rgba  # noqa: E402
from tweenbit.sprite_io import (  # noqa: E402
    fit_cell, on_background, parts_of, read_rgba, sheet, split_strip, to_gif, to_png, unfit,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("TWEENBIT_MODEL_DIR", ROOT / "models"))
MODEL_FILES = {"Tween-Bit": "tweenbit.pt", "RGB U-Net": "rgb_unet.pt"}

st.set_page_config(page_title="Tween-Bit", page_icon="🎞️", layout="wide")
torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))


# ----------------------------------------------------------------------------- loading
@st.cache_data
def load_config() -> dict:
    p = APP_DIR / "app_config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _maybe_download(fname: str) -> Path | None:
    """Optional: fetch weights from a Hugging Face model repo (env TWEENBIT_HF_REPO=user/repo)."""
    repo = os.environ.get("TWEENBIT_HF_REPO")
    if not repo:
        return None
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=repo, filename=fname))
    except Exception:
        return None


@st.cache_resource
def load_models() -> dict:
    models = {}
    for name, fname in MODEL_FILES.items():
        path = MODEL_DIR / fname
        if not path.exists():
            path = _maybe_download(fname)
        if path is None or not Path(path).exists():
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = TweenNet(head=cfg["head"], base=cfg["base"], depth=cfg["depth"],
                         copy_prior=not cfg.get("no_copy", False))
        model.load_state_dict(ckpt["model"])
        model.eval()
        models[name] = {"model": model, "config": cfg, "epoch": ckpt.get("epoch"), "val": ckpt.get("val", {})}
    return models


@st.cache_resource
def load_demo() -> dict:
    z = np.load(APP_DIR / "demo_sprites.npz")
    return {k: z[k] for k in z.files}


def methods_available(models: dict) -> dict:
    out = {}
    for name in MODEL_FILES:
        if name in models:
            m = models[name]["model"]
            out[name] = (lambda mm: (lambda b: predict_slots(mm, b)))(m)
    out["Blend"] = blend
    out["Copy previous"] = copy_prev
    return out


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def inbetween_many(triplets: list[tuple], method_fns: dict, chunk: int = 8) -> list[dict]:
    """triplets: list of (prev, mid_or_None, next) uint8 64x64x4. Returns per triplet {method: rgba}.

    Runs in small chunks so memory stays low on free hosting (a batch of 8 needs ~50 MB).
    """
    outs = []
    for start in range(0, len(triplets), chunk):
        items = []
        for a, b, c in triplets[start:start + chunk]:
            mid = b if b is not None else a
            items.append(make_item(a, mid, c, parts_of(a), parts_of(mid), parts_of(c)))
        batch = collate([to_tensors(x) for x in items])
        part = [{"_moving": x["moving"]} for x in items]
        for name, fn in method_fns.items():
            rgba = slots_to_rgba(fn(batch), batch)
            rgba = (rgba.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
            for i in range(len(items)):
                part[i][name] = rgba[i]
        outs += part
    return outs


def moving_accuracy(pred: np.ndarray, real: np.ndarray, moving: np.ndarray) -> float:
    ok = np.all(pred == real, -1)
    return float(ok[moving].mean()) if moving.any() else 1.0


# ----------------------------------------------------------------------------- sidebar
cfg_app = load_config()
models = load_models()
demo = load_demo()
ANIMS = [str(a) for a in demo["anim_names"]]
DIRS = [str(d) for d in demo["dir_names"]]

with st.sidebar:
    st.title("🎞️ " + cfg_app.get("title", "Tween-Bit"))
    st.caption(cfg_app.get("subtitle", "Can a CNN draw the missing frame of a pixel-art animation?"))
    if cfg_app.get("team"):
        st.markdown(f"**By:** {cfg_app['team']}")
    if cfg_app.get("course"):
        st.markdown(f"**Course:** {cfg_app['course']}")
    links = [f"[{k}]({cfg_app[v]})" for k, v in (("Code", "repo_url"), ("Report", "report_url")) if cfg_app.get(v)]
    if links:
        st.markdown(" · ".join(links))
    st.divider()
    scale = st.slider("Zoom (pixels per sprite pixel)", 3, 8, 5, key="scale")
    bg = st.radio("Background", ["checker", "grey", "white", "dark"], horizontal=True, key="bg")
    st.divider()
    st.subheader("Loaded models")
    if not models:
        st.warning("No model weights found in `models/`. Only the Blend and Copy baselines are available.")
    for name, info in models.items():
        c = info["config"]
        val = info["val"].get("acc_moving")
        how = c.get("note") or (f"trained on {c.get('train_triplets', 0):,} triplets for "
                                f"{info.get('epoch', '?')} epochs on {c.get('device', '?')}")
        st.markdown(
            f"**{name}** ({c.get('params', 0) / 1e6:.2f} M params): {how}"
            + (f". Validation accuracy on moving pixels: **{val:.1%}**" if val is not None else "")
        )


def show(rgba, caption):
    st.image(on_background(rgba, scale, bg), caption=caption)


METHODS = methods_available(models)
DEFAULT_METHODS = [m for m in ("Tween-Bit", "RGB U-Net", "Blend") if m in METHODS]

st.title("Tween-Bit: pixel-art in-betweening")
st.write(
    "Give it two keyframes of a pixel-art sprite and it draws the frame in between. Each pixel is a "
    "**classification** over the colours already in the keyframes, so the result is always palette-exact, "
    "unlike ordinary interpolation, which blends colours into blur."
)

tab_one, tab_cycle, tab_quiz, tab_about = st.tabs(
    ["✏️ Draw one in-between", "🔁 Animate a whole cycle", "🕵️ Real or Tween?", "ℹ️ About"]
)


# ----------------------------------------------------------------------------- helpers for demo picking
def demo_picker(prefix: str, need_len: int = 3):
    labels = [str(x) for x in demo["labels"]]
    seq = demo["seq"]
    c1, c2, c3 = st.columns([3, 2, 1])
    li = c1.selectbox("Character", range(len(labels)), format_func=lambda i: labels[i], key=f"{prefix}_char")
    rows = [k for k in range(len(seq)) if seq[k, 4] == li and seq[k, 1] >= need_len]
    anims = sorted(set(int(seq[k, 2]) for k in rows))
    ai = c2.selectbox("Animation", anims, format_func=lambda a: ANIMS[a], key=f"{prefix}_anim")
    dirs = sorted(set(int(seq[k, 3]) for k in rows if seq[k, 2] == ai))
    di = c3.selectbox("Facing", dirs, format_func=lambda d: DIRS[d], key=f"{prefix}_dir")
    k = next(k for k in rows if seq[k, 2] == ai and seq[k, 3] == di)
    s, L, _, _, _, loops = seq[k].tolist()
    return demo["frames"][s:s + L], bool(loops)


# ----------------------------------------------------------------------------- tab 1
with tab_one:
    src = st.radio("Keyframes from", ["Demo sprites", "Upload my own"], horizontal=True, key="one_src")
    chosen = st.multiselect("Methods to compare", list(METHODS), default=DEFAULT_METHODS, key="one_methods")
    a = b = c = None
    placement = None
    if src == "Demo sprites":
        frames, loops = demo_picker("one")
        T = len(frames)
        g = st.radio("Gap", [1, 2], horizontal=True, key="one_gap",
                     help="Gap 1: predict frame t from t-1 and t+1. Gap 2: from t-2 and t+2 (harder).")
        lo, hi = (0, T - 1) if loops else (g, T - 1 - g)
        if hi < lo:
            st.info("This sequence is too short for gap 2. Pick gap 1 or another animation.")
        else:
            t = st.slider("Which frame to redraw", lo, hi, (lo + hi) // 2, key="one_t") if hi > lo else lo
            a, b, c = frames[(t - g) % T], frames[t], frames[(t + g) % T]
    else:
        st.caption("PNG with a transparent background works best (no alpha? the top-left colour is treated as "
                   "background). Both keyframes must be the same size, up to 64×64 px or a whole-number "
                   "upscale of it (e.g. 128×128).")
        u1, u2 = st.columns(2)
        f_prev = u1.file_uploader("Previous keyframe", type=["png", "gif", "webp"], key="one_up_prev")
        f_next = u2.file_uploader("Next keyframe", type=["png", "gif", "webp"], key="one_up_next")
        if f_prev and f_next:
            ra, rc = read_rgba(f_prev), read_rgba(f_next)
            if ra.shape != rc.shape:
                st.error(f"The two images differ in size ({ra.shape[1]}×{ra.shape[0]} vs {rc.shape[1]}×{rc.shape[0]}).")
            else:
                (a, placement), (c, _) = fit_cell(ra), fit_cell(rc)

    if a is not None and c is not None and chosen:
        res = inbetween_many([(a, b, c)], {m: METHODS[m] for m in chosen})[0]
        cols = st.columns(len(chosen) + 2 + (b is not None))
        with cols[0]:
            show(a, "Previous")
        i = 1
        if b is not None:
            with cols[1]:
                show(b, "REAL (artist)")
            i = 2
        for m in chosen:
            with cols[i]:
                cap = m
                if b is not None:
                    cap += f" · {moving_accuracy(res[m], b, res['_moving']):.0%} of moving px exact"
                show(res[m], cap)
            i += 1
        with cols[i]:
            show(c, "Next")

        main = "Tween-Bit" if "Tween-Bit" in chosen else chosen[0]
        st.subheader(f"{main} in motion")
        g1, g2 = st.columns(2)
        with g1:
            st.image(to_gif([a, res[main], c, res[main]], ms=180, scale=scale, bg=bg), caption=f"prev → {main} → next")
        if b is not None:
            with g2:
                st.image(to_gif([a, b, c, b], ms=180, scale=scale, bg=bg), caption="prev → REAL → next")
        out_frame = unfit(res[main], placement) if placement else res[main]
        d1, d2 = st.columns(2)
        d1.download_button("Download frame (PNG, original size)", to_png(out_frame), "tweenbit_frame.png",
                           "image/png", key="one_dl1")
        d2.download_button("Download frame (PNG, ×8)", to_png(out_frame, 8), "tweenbit_frame_x8.png",
                           "image/png", key="one_dl8")


# ----------------------------------------------------------------------------- tab 2
with tab_cycle:
    st.write("Fill a whole animation. **Double the frame rate** inserts a new drawing between every pair of "
             "frames. **Redraw every other frame** hides half the frames and lets the model redraw them, so you "
             "can compare with the original.")
    src2 = st.radio("Animation from", ["Demo sprites", "Upload a sprite strip"], horizontal=True, key="cyc_src")
    mode = st.radio("Mode", ["Double the frame rate", "Redraw every other frame"], horizontal=True, key="cyc_mode")
    model_name = st.selectbox("Model", [m for m in METHODS], key="cyc_model")
    ms = st.slider("Milliseconds per frame", 60, 400, 140, 10, key="cyc_ms")
    frames, loops, places = None, True, None
    if src2 == "Demo sprites":
        frames, loops = demo_picker("cyc", need_len=3)
        frames = list(frames)
    else:
        st.caption("One PNG with the frames side by side (left to right). Frames are assumed square and as "
                   "tall as the image unless you set a width.")
        f_strip = st.file_uploader("Sprite strip", type=["png", "gif", "webp"], key="cyc_up")
        fw = st.number_input("Frame width in px (0 = square frames)", 0, 512, 0, key="cyc_fw")
        loops = st.checkbox("The animation loops (last frame leads back to the first)", True, key="cyc_loop")
        if f_strip:
            arr = read_rgba(f_strip)
            if not fw and arr.shape[1] % arr.shape[0]:
                st.warning(f"The strip is {arr.shape[1]}×{arr.shape[0]} px: its width is not a whole multiple of "
                           "its height, so the frames are probably not square. Enter the frame width above.")
            raw = split_strip(arr, int(fw) or None)
            if len(raw) < 2:
                st.error("Found fewer than 2 frames. Check the frame width.")
            else:
                fitted = [fit_cell(f) for f in raw]
                frames, places = [f for f, _ in fitted], [p for _, p in fitted]
    if frames is not None and len(frames) >= 2:
        fn = {model_name: METHODS[model_name]}
        T = len(frames)
        result = None
        if mode == "Double the frame rate":
            pairs = [(frames[t], None, frames[(t + 1) % T]) for t in range(T if loops else T - 1)]
            mids = [r[model_name] for r in inbetween_many(pairs, fn)]
            result = []
            for t in range(T):
                result.append(frames[t])
                if t < len(mids):
                    result.append(mids[t])
            g1, g2 = st.columns(2)
            with g1:
                st.image(to_gif(frames, ms * 2, scale, bg), caption=f"Original: {T} frames")
            with g2:
                st.image(to_gif(result, ms, scale, bg), caption=f"With {model_name} in-betweens: {len(result)} frames")
        elif T < 3:
            st.error("Need at least 3 frames to redraw every other one.")
        else:
            idx = [t for t in range(1, T, 2) if loops or t + 1 < T]
            trip = [(frames[t - 1], frames[t], frames[(t + 1) % T]) for t in idx]
            outs = inbetween_many(trip, fn)
            result = list(frames)
            accs = []
            for t, r in zip(idx, outs):
                result[t] = r[model_name]
                accs.append(moving_accuracy(r[model_name], frames[t], r["_moving"]))
            g1, g2 = st.columns(2)
            with g1:
                st.image(to_gif(frames, ms, scale, bg), caption="Original")
            with g2:
                st.image(to_gif(result, ms, scale, bg),
                         caption=f"Every other frame by {model_name} · {np.mean(accs):.0%} of moving pixels exact")
        if result is not None:
            # back to the user's own frame size for the downloads
            out_frames = [unfit(f, places[0]) for f in result] if places else result
            d1, d2 = st.columns(2)
            d1.download_button("Download GIF", to_gif(result, ms, scale, bg), "tweenbit_cycle.gif", "image/gif",
                               key="cyc_gif")
            d2.download_button("Download sprite strip (PNG)", to_png(sheet(out_frames)), "tweenbit_strip.png",
                               "image/png", key="cyc_png")


# ----------------------------------------------------------------------------- tab 3
def new_quiz(n_rounds: int = 8, seed: int | None = None) -> dict:
    rng = random.Random(seed)
    seq = demo["seq"]
    name = "Tween-Bit" if "Tween-Bit" in METHODS else next(iter(METHODS))
    cands = []
    for _ in range(40):
        k = rng.randrange(len(seq))
        s, L, _, _, _, loops = seq[k].tolist()
        if L < 3:
            continue
        t = rng.randrange(1, L - 1)
        cands.append((demo["frames"][s + t - 1], demo["frames"][s + t], demo["frames"][s + t + 1]))
    outs = inbetween_many(cands, {name: METHODS[name]})
    rounds = []
    for (a, b, c), r in zip(cands, outs):
        fake = r[name]
        if np.array_equal(fake, b) or r["_moving"].mean() < 0.06:
            continue
        real_first = rng.random() < 0.5
        A, B = ([a, b, c, b], [a, fake, c, fake]) if real_first else ([a, fake, c, fake], [a, b, c, b])
        rounds.append({"A": A, "B": B, "real": "A" if real_first else "B"})
        if len(rounds) >= n_rounds:
            break
    return {"rounds": rounds, "i": 0, "score": 0, "picked": None, "model": name}


with tab_quiz:
    st.write("One middle frame was drawn by an artist, the other by the model. Which one is **real**?")
    if "quiz" not in st.session_state:
        st.session_state.quiz = new_quiz(seed=random.randrange(10_000))
    q = st.session_state.quiz
    if not q["rounds"]:
        st.info("The model got the sampled frames exactly right, so there is nothing to ask. Press New game.")
    elif q["i"] >= len(q["rounds"]):
        n = len(q["rounds"])
        st.success(f"Done! You scored {q['score']} / {n}. Guessing at random averages {n / 2:.0f}: "
                   "the closer you were to that, the better the model fooled you.")
    else:
        r = q["rounds"][q["i"]]
        st.markdown(f"**Round {q['i'] + 1} of {len(q['rounds'])}** · score {q['score']}")
        c1, c2 = st.columns(2)
        for col, key in ((c1, "A"), (c2, "B")):
            with col:
                st.image(to_gif(r[key], 220, scale, bg), caption=key)
                if st.button(f"{key} is real", key=f"quiz_pick_{key}_{q['i']}", disabled=q["picked"] is not None):
                    q["picked"] = key
                    q["score"] += int(key == r["real"])
                    st.rerun()
        if q["picked"] is not None:
            if q["picked"] == r["real"]:
                st.success(f"Correct: {r['real']} was drawn by the artist.")
            else:
                st.error(f"Fooled! {r['real']} was the real one; the other was drawn by {q['model']}.")
            if st.button("Next round →", key=f"quiz_next_{q['i']}"):
                q["i"] += 1
                q["picked"] = None
                st.rerun()
    if st.button("New game", key="quiz_new"):
        st.session_state.quiz = new_quiz(seed=random.randrange(10_000))
        st.rerun()


# ----------------------------------------------------------------------------- tab 4
with tab_about:
    st.subheader("How it works")
    st.markdown(
        "- **Input:** the previous and next frames (64×64 RGBA, 8 channels).\n"
        "- **Backbone:** a U-Net (≈1.9 M parameters) gives every pixel a 32-number feature vector.\n"
        "- **Palette head:** every colour in the two keyframes gets its own vector from a small MLP. "
        "Each pixel scores each colour with a dot product, plus a learned bonus for the colour it had "
        "in the previous or next frame. The best-scoring colour wins.\n"
        "- **Training:** per-pixel cross-entropy against the real middle frame, with moving pixels weighted ×5.\n"
        "- **Comparisons:** the same U-Net regressing RGB (then snapped to the palette), plus *blend* "
        "(average both keyframes) and *copy previous*."
    )
    st.subheader("Data and credits")
    st.markdown(
        "Training data: 420 characters composed from the "
        "[Universal LPC Spritesheet Character Generator](https://github.com/liberatedpixelcup/Universal-LPC-Spritesheet-Character-Generator) "
        "art (Liberated Pixel Cup contributors), licensed per asset under **CC-BY-SA 3.0 / GPL 3.0 / OGA-BY 3.0**. "
        "The demo sprites in this app are derived from that art and shared under CC-BY-SA 3.0. "
        "The full per-artist credit list is below."
    )
    credits = APP_DIR / "CREDITS.csv"
    if credits.exists():
        st.download_button("Download the artist credits (CREDITS.csv)", credits.read_bytes(), "CREDITS.csv",
                           "text/csv", key="about_credits")
    st.subheader("Demo sprite set")
    st.write(f"{len(demo['labels'])} characters ({int(sum(str(x).startswith('Test') for x in demo['labels']))} "
             "from the test split, the rest with clothing styles and heads never seen in training), "
             f"{len(demo['seq'])} animation sequences.")
