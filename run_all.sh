#!/usr/bin/env bash
# Run the whole Tween-Bit pipeline end to end (about 45-75 min on a free Colab T4 GPU).
# Usage:  bash run_all.sh            (full run)
#         QUICK=1 bash run_all.sh    (5-10 minute smoke test with tiny settings, CPU is fine)
set -euo pipefail

if [[ "${QUICK:-0}" == "1" ]]; then
  EPOCHS=1; MAXTRAIN="--max-train 2000"; MAXEVAL="--max-items 500"; CRITIC="--epochs 1 --max-train 500 --max-test 300"
  FLOW=""   # RAFT is slow on CPU; the full run includes it
else
  EPOCHS=15; MAXTRAIN=""; MAXEVAL="--max-items 4000"; CRITIC="--epochs 4"
  FLOW="--with-flow"
fi

# Phase 2 - data (skipped if it already exists)
if [[ ! -f data/tweenbit/train.npz ]]; then
  python -m tweenbit.build_dataset --download
fi

# Phase 3 - models
python -m tweenbit.train --head palette --out runs/tweenbit --epochs "$EPOCHS" $MAXTRAIN
python -m tweenbit.train --head rgb     --out runs/rgb_unet --epochs "$EPOCHS" $MAXTRAIN

# Phase 3/4 - evaluation (baselines + both models; full run adds pretrained RAFT optical flow)
MODELS="tweenbit=runs/tweenbit/best.pt rgb_unet=runs/rgb_unet/best.pt"
python -m tweenbit.evaluate --models $MODELS $FLOW $MAXEVAL

# Phase 4 - critic + figures + quiz
python -m tweenbit.critic --models $MODELS $CRITIC
python -m tweenbit.viz --models $MODELS

# Web app weights (full runs only, so a quick test never overwrites real weights)
if [[ "${QUICK:-0}" != "1" ]]; then
  mkdir -p models
  cp runs/tweenbit/best.pt models/tweenbit.pt
  cp runs/rgb_unet/best.pt models/rgb_unet.pt
  echo "Copied the trained weights to models/ for the web app (streamlit run app/streamlit_app.py)"
fi

echo "Done. Results in results/ (summary.csv, *.png, critic.json) and results/figures/ (samples, GIFs, quiz.html)"
