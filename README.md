# Tween-Bit: Can a CNN Draw the Missing Frame?

**Deep Learning case study. Pixel-art in-betweening as per-pixel palette classification.**

Given two keyframes of a pixel-art sprite animation, Tween-Bit draws the frame in between.
Unlike ordinary video interpolation, which blends colours and produces blurry, off-palette pixels,
Tween-Bit treats every pixel as a *classification* over the colours that already exist in the
keyframes. Its output is always palette-exact, the way a pixel artist would draw it.

| | |
|---|---|
| Task | Frame interpolation: (frame t−g, frame t+g) → frame t, with g = 1 or 2 |
| Data | 420 procedurally composed characters from the Liberated Pixel Cup (LPC) art, 8 animations, 4 directions: **86,960 training triplets** |
| Model | U-Net (1.9M params) + palette pointer head (pixel features · colour embeddings + copy prior) |
| Comparisons | copy-previous-frame, blend+snap, pretrained RAFT optical flow (torchvision), RGB-regression U-Net |
| Metrics | accuracy on moving pixels, macro-F1 over body parts, 7×7 part confusion matrix, silhouette IoU, Real-or-Tween critic detection rate |
| Generalisation tests | unseen characters (`test`), held-out clothing/hair styles + non-human heads (`ood`), your own hand-drawn sprites (`user`) |

**New here? Start with [`docs/Tween-Bit_Execution_Guide.pdf`](docs/Tween-Bit_Execution_Guide.pdf).** It walks through
every step, from this zip to a trained model and a live web app.

## Quick start (Google Colab, free T4 GPU)

1. Open `notebooks/TweenBit_Colab.ipynb` in Colab and set **Runtime → Change runtime type → T4 GPU**.
2. Upload `tween-bit.zip` (and optionally the prebuilt `tween-bit-data.zip`) to the Colab file panel or your Drive.
3. **Runtime → Run all.** A full run takes roughly 45–75 minutes. Results are copied to `MyDrive/tween-bit-results/`.

## Quick start (local / terminal)

```bash
pip install -r requirements.txt
QUICK=1 bash run_all.sh      # 5-10 minute smoke test with tiny settings (CPU is fine)
bash run_all.sh              # full run (GPU strongly recommended)
```

Or step by step:

```bash
python -m tweenbit.build_dataset --download                     # Phase 2: data  (~8 min, CPU)
python -m tweenbit.evaluate                                     # baselines only
python -m tweenbit.train --head palette --out runs/tweenbit     # Phase 3: proposed model
python -m tweenbit.train --head rgb     --out runs/rgb_unet     # Phase 3: comparison model
MODELS="tweenbit=runs/tweenbit/best.pt rgb_unet=runs/rgb_unet/best.pt"
python -m tweenbit.evaluate --models $MODELS --with-flow        # Phase 4: all metrics + plots
python -m tweenbit.critic   --models $MODELS                    # Phase 4: Real-or-Tween critic
python -m tweenbit.viz      --models $MODELS                    # Phase 5: figures, GIFs, quiz.html
```

Each command prints its options with `--help`.

## Web app (Streamlit): run it and deploy it

The app in `app/streamlit_app.py` has four tabs: draw one in-between (demo sprites or your own PNGs),
animate a whole cycle (double a sprite strip's frame rate), a *Real or Tween?* game, and an About page.
It reads `models/tweenbit.pt` and `models/rgb_unet.pt`. The repo ships small **demo weights from the CPU
pilot**. `run_all.sh` and notebook section 10 replace them with your trained `best.pt` files.

```bash
# run locally
pip install -r requirements.txt streamlit
streamlit run app/streamlit_app.py            # opens http://localhost:8501

# deploy to Hugging Face Spaces (Docker SDK; one command, creates the Space for you)
pip install huggingface_hub
hf auth login                                  # token with WRITE access
python -m tweenbit.deploy_hf --space YOUR-USERNAME/tween-bit

# or run the same container anywhere
docker build -t tween-bit . && docker run -p 8501:8501 tween-bit
```

**Streamlit Community Cloud:** push this repo to GitHub, open share.streamlit.io → *Create app* →
*Yup, I have an app*. Set main file path = `app/streamlit_app.py`. Under *Advanced settings*, choose
**Python 3.12** (so `app/requirements.txt` installs the small CPU-only PyTorch), then *Deploy*.

Edit `app/app_config.json` to show your group name, course and links in the sidebar.

## Train on your own PC (Windows, NVIDIA GPU)

No Colab needed, and nothing is lost if the run is interrupted. Full walkthrough:
[`docs/Tween-Bit_Local_Training_Guide.pdf`](docs/Tween-Bit_Local_Training_Guide.pdf).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1            # one time: environment, GPU PyTorch, dataset
powershell -ExecutionPolicy Bypass -File scripts\train_local.ps1 -Quick     # 5-10 minute test
powershell -ExecutionPolicy Bypass -File scripts\train_local.ps1            # the real run
powershell -ExecutionPolicy Bypass -File scripts\train_local.ps1 -Ablations # ...plus the two ablations
```

Stop it any time and run the same command again: finished steps are skipped, and an interrupted training run
continues from its last finished epoch (`python -m tweenbit.train ... --resume`). On Linux or macOS use
`python -m tweenbit.pipeline` with the same options (`--quick`, `--ablations`, `--status`).

## Repository layout

```
docs/Tween-Bit_Execution_Guide.pdf       step-by-step guide: 14 steps, plans, troubleshooting, presentation
docs/Tween-Bit_Local_Training_Guide.pdf  training on your own Windows PC instead of Colab
tweenbit/
  lpc.py            reads the ULPC sprite repo, recolours + composites random characters, part maps
  build_dataset.py  downloads LPC art (pinned commit) and writes data/tweenbit/{train,val,test,ood}.npz + stats.json
  data.py           triplets, per-triplet palettes, PyTorch Dataset
  models.py         U-Net backbone, palette head (Tween-Bit), RGB head, critic CNN
  baselines.py      copy_prev, blend+snap, RAFT optical-flow interpolation
  metrics.py        moving-pixel accuracy, macro-F1, confusion matrix, silhouette IoU
  train.py          training loop (AdamW, one-cycle LR, AMP), history.json + curves.png
  evaluate.py       summary.csv, confusion matrices, comparison and per-animation charts
  critic.py         Real-or-Tween critic (trained on val, tested on test)
  viz.py            sample grids with error maps, AI-in-between loop GIFs, quiz.html
  user_sprites.py   import your own hand-drawn sprite strips as a test split
  sprite_io.py      reads, fits and exports sprites for the web app (PNG strips, GIFs)
  make_demo.py      builds app/demo_sprites.npz from the test and ood splits
  deploy_hf.py      one-command deploy to a Hugging Face Docker Space
  pipeline.py       runs every step in order, skips finished ones, resumes interrupted training
scripts/
  setup_local.ps1   Windows: one-time setup (Python environment, GPU PyTorch, dataset)
  train_local.ps1   Windows: run / resume the whole pipeline
app/
  streamlit_app.py  the web app (4 tabs)
  requirements.txt  pinned app dependencies (CPU-only PyTorch on Python 3.12)
  app_config.json   title, team, course and links shown in the sidebar
  demo_sprites.npz  demo characters for the app
  CREDITS.csv       LPC artist credits (required by the art licences)
models/             tweenbit.pt, rgb_unet.pt: the weights the app loads (demo weights until you replace them)
notebooks/TweenBit_Colab.ipynb
pilot/              results of the CPU pilot run (figures, history, summary tables)
Dockerfile, .streamlit/config.toml   container and settings for Hugging Face Spaces
run_all.sh
```

## Data splits

| split | characters | triplets (gap 1+2) | what it tests |
|---|---|---|---|
| train | 300 | 86,960 | – |
| val | 40 | 11,728 | model selection, critic training |
| test | 40 | 11,648 | new characters built from seen item styles |
| ood | 40 | 12,016 | held-out hair/clothes/legs/shoes styles + non-human heads (orc, wolf, lizard…) |
| user | yours | – | your own pixel art |

The build is deterministic. `stats.json` contains a `frames_sha1` per split so every group member can check they have identical data.

## Why "moving pixels"?

About 78% of every frame is transparent background that never changes, so "do nothing" already
gets >90% plain pixel accuracy. The headline numbers are therefore computed only on pixels that
change somewhere in the triplet (about 15% of each frame).

## Credits and licences

* **Code:** MIT (your group's choice, edit as needed).
* **Sprite art:** Liberated Pixel Cup / Universal LPC Spritesheet Character Generator contributors,
  licensed CC-BY-SA 3.0 / GPL 3.0 / OGA-BY 3.0 (per asset). The full per-asset author list is in
  `data/tweenbit/CREDITS.csv` (copied from the ULPC repo). The derived dataset is released under
  **CC-BY-SA 3.0**, and you must keep the credits file with it.
  Source: https://github.com/liberatedpixelcup/Universal-LPC-Spritesheet-Character-Generator (commit `86a3719`).
* RAFT weights: torchvision (`Raft_Small_Weights.DEFAULT`).
