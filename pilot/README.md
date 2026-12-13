# Pilot run (CPU) — for reference only

These results come from a short CPU test of the full pipeline, run before handing the project over.
They are a **floor**, not your final numbers: replace them with your own Colab GPU run.

| Setting | Pilot | Full run (notebook default) |
|---|---|---|
| Device | CPU (2 cores) | Colab T4 GPU |
| Training triplets | 16,000 (random subset) | 86,960 (all) |
| Epochs | 3 | 15 |
| Evaluation | 2,000 triplets per split | 4,000 per split |
| RAFT flow baseline | not run (too slow on CPU) | included |
| Critic | 3 epochs, 2,000 val triplets | 4 epochs, 6,000 val triplets |

Headline (test split, accuracy on moving pixels): Tween-Bit 33.8%, RGB U-Net 27.4%, copy_prev 22.9%, blend 8.3%.
OOD split: Tween-Bit 33.7%, RGB U-Net 27.2%, copy_prev 23.9%, blend 8.6%.
Critic detection rate (lower = more convincing): Tween-Bit 87.5%, RGB U-Net 92.4%, blend 99.6%, copy_prev 100%; real frames accepted 77.4%.

Files: `runs/*/curves.png` + `history.json` (training), `results/summary.csv`, `results/*.png` (comparison,
per-animation, confusion matrices, critic), `results/figures/` (samples, loop GIFs, quiz.html).
