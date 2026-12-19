"""Plot train and validation loss for every Phase 3 run found in results/phase3/<run>_loss_log.csv.

    python plot_loss_curves.py        # -> results/phase3/loss_curves.png
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = "results/phase3"
RUNS = [("lora", "LoRA (16-bit base)"), ("qlora", "QLoRA (4-bit base)"), ("unsloth", "QLoRA with Unsloth")]

available_runs = [(run, label) for run, label in RUNS if os.path.exists(f"{RESULTS_DIR}/{run}_loss_log.csv")]
figure, axes = plt.subplots(1, len(available_runs), figsize=(4.2 * len(available_runs), 3.2), sharey=True)
axes = [axes] if len(available_runs) == 1 else axes
for axis, (run, label) in zip(axes, available_runs):
    rows = list(csv.DictReader(open(f"{RESULTS_DIR}/{run}_loss_log.csv")))
    for loss_type, color in (("train", "#4C72B0"), ("val", "#DD8452")):
        points = [(int(row["step"]), float(row["loss"])) for row in rows if row["type"] == loss_type]
        axis.plot(*zip(*points), color=color, marker="o" if loss_type == "val" else None, markersize=3,
                  linewidth=1.4, label=f"{loss_type} loss")
    val_points = [(int(row["step"]), float(row["loss"])) for row in rows if row["type"] == "val"]
    best_step, best_loss = min(val_points, key=lambda point: point[1])
    axis.axvline(best_step, color="grey", linestyle="--", linewidth=1)
    axis.annotate(f"best val {best_loss:.3f}\n(step {best_step})", (best_step, best_loss),
                  xytext=(8, 25), textcoords="offset points", fontsize=8)
    axis.set_title(label, fontsize=10)
    axis.set_xlabel("step")
    axis.grid(alpha=0.3)
axes[0].set_ylabel("loss")
axes[0].legend(fontsize=8)
figure.tight_layout()
figure.savefig(f"{RESULTS_DIR}/loss_curves.png", dpi=200)
print("saved", f"{RESULTS_DIR}/loss_curves.png", [run for run, _ in available_runs])
