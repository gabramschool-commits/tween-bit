"""Deploy the web app to a Hugging Face Space in one command.

    pip install huggingface_hub
    hf auth login                      # paste a token with WRITE access (huggingface.co/settings/tokens)
    python -m tweenbit.deploy_hf --space YOUR-USERNAME/tween-bit

Options:
    --model runs/tweenbit/best.pt      use your own trained Tween-Bit weights (default: models/tweenbit.pt)
    --rgb   runs/rgb_unet/best.pt      also ship the RGB U-Net for comparison (default: models/rgb_unet.pt)
    --private                          create the Space as private
    --dry-run                          only build the folder (hf_space/) and show what would be uploaded

The Space uses the Docker SDK (Hugging Face retired the built-in Streamlit SDK in 2025); the
Dockerfile in this repo installs app/requirements.txt and runs Streamlit on port 8501.
The first build takes ~3-5 minutes; after that the Space sleeps when idle and wakes on visit.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: Tween-Bit
emoji: 🎞️
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: Pixel-art in-betweening with a palette-classifying U-Net
---

# Tween-Bit: can a CNN draw the missing frame?

Give it two keyframes of a pixel-art sprite and it draws the frame in between. Every pixel is a
classification over the colours already in the keyframes, so the output is always palette-exact.

* **Draw one in-between:** demo sprites or your own PNG keyframes
* **Animate a whole cycle:** double the frame rate of a sprite strip
* **Real or Tween?:** guess which middle frame the artist drew

Model: U-Net (~1.9 M parameters) with a palette-pointer output head, trained on frame triplets
composed from Liberated Pixel Cup sprites.

Sprite art: Liberated Pixel Cup / Universal LPC Spritesheet Character Generator contributors,
CC-BY-SA 3.0 / GPL 3.0 / OGA-BY 3.0. Per-artist credits are in `app/CREDITS.csv`.
Code: MIT.
"""

APP_FILES = ["streamlit_app.py", "requirements.txt", "demo_sprites.npz", "app_config.json", "CREDITS.csv"]


def build_folder(out: Path, model: Path | None, rgb: Path | None) -> Path:
    if out.exists():
        shutil.rmtree(out)
    (out / "app").mkdir(parents=True)
    (out / "models").mkdir()
    (out / "tweenbit").mkdir()
    (out / ".streamlit").mkdir()
    for f in (ROOT / "tweenbit").glob("*.py"):
        shutil.copy(f, out / "tweenbit" / f.name)
    for name in APP_FILES:
        src = ROOT / "app" / name
        if src.exists():
            shutil.copy(src, out / "app" / name)
    for src, name in ((model or ROOT / "models" / "tweenbit.pt", "tweenbit.pt"),
                      (rgb or ROOT / "models" / "rgb_unet.pt", "rgb_unet.pt")):
        if Path(src).exists():
            shutil.copy(src, out / "models" / name)
        elif name == "tweenbit.pt":
            raise SystemExit(f"Model weights not found: {src}. Train first or pass --model.")
    shutil.copy(ROOT / "Dockerfile", out / "Dockerfile")
    shutil.copy(ROOT / ".streamlit" / "config.toml", out / ".streamlit" / "config.toml")
    if (ROOT / "LICENSE").exists():
        shutil.copy(ROOT / "LICENSE", out / "LICENSE")
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True, help="YOUR-USERNAME/space-name")
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--rgb", type=Path, default=None)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "hf_space", help="staging folder")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="default: HF_TOKEN or your `hf auth login`")
    args = ap.parse_args(argv)

    folder = build_folder(args.out, args.model, args.rgb)
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    size = sum((folder / f).stat().st_size for f in files) / 1e6
    print(f"[deploy] staged {len(files)} files ({size:.1f} MB) in {folder}")
    if args.dry_run:
        print("\n".join("   " + f for f in files))
        return

    from huggingface_hub import HfApi

    api = HfApi(token=args.token)
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=args.space, repo_type="space",
                      commit_message="Deploy Tween-Bit web app")
    print(f"[deploy] done. Your app builds in a few minutes at https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
