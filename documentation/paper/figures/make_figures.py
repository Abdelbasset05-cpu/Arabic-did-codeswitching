"""Paper figures, built from the saved results (run from this folder: python make_figures.py)."""
import glob
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
R1 = "../../../results/exp01_clean_benchmark"
R3 = "../../../results/exp03_codeswitch_augmentation"


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]


# ---------- Fig. 1: Char-TF architecture ----------
W, H = 3.45, 2.0
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
def box(x, y, w, h, text, fc="white", ec="black", lw=0.7, fs=6.2, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.03", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight)
left = ["Characters (max 128; 57-symbol vocabulary)", "Embedding: character + position (d = 128)",
        "Encoder block \u00d7 2", "Mean pooling over real characters", "Linear layer \u2192 6 varieties (softmax)"]
bw, bh, gap, x0 = 1.62, 0.27, 0.11, 0.04
ytop = H - 0.08 - bh
ylist = [ytop - i * (bh + gap) for i in range(5)]
for i, (y, t) in enumerate(zip(ylist, left)):
    box(x0, y, bw, bh, t, fc="#d9d9d9" if i == 2 else "white", weight="bold" if i == 2 else "normal", fs=5.6)
    if i < 4:
        ax.add_patch(FancyArrowPatch((x0 + bw / 2, y), (x0 + bw / 2, y - gap), arrowstyle="-|>", mutation_scale=5, lw=0.6))
# expanded encoder block
ex, ew = 1.86, 1.55
inner = ["LayerNorm", "Multi-head self-attention, 4 heads", "(hand-written, padding mask)", "+ residual",
         "LayerNorm", "Feed-forward 128\u2192256\u2192128 (GELU)", "+ residual"]
rows = [["LayerNorm"], ["Multi-head self-attention (4 heads,", "hand-written, padding mask)"], ["+ residual connection"],
        ["LayerNorm"], ["Feed-forward 128\u2192256\u2192128, GELU"], ["+ residual connection"]]
ax.add_patch(FancyBboxPatch((ex, 0.08), ew, H - 0.16, boxstyle="round,pad=0,rounding_size=0.04", fc="#f2f2f2", ec="black", lw=0.7))
ax.text(ex + ew / 2, H - 0.2, "One pre-LayerNorm encoder block", ha="center", va="center", fontsize=5.9, weight="bold")
heights = [0.18, 0.28, 0.18, 0.18, 0.18, 0.18]
y = H - 0.36
for r, h in zip(rows, heights):
    y -= h
    box(ex + 0.08, y, ew - 0.16, h, "\n".join(r), fs=5.4, ec="0.35", lw=0.5)
    y -= 0.045
# dashed link from the encoder box to the expansion
yb = ylist[2]
ax.plot([x0 + bw, ex], [yb + bh, H - 0.08], ls="--", lw=0.5, color="0.4")
ax.plot([x0 + bw, ex], [yb, 0.08], ls="--", lw=0.5, color="0.4")
plt.savefig("fig1_chartf_architecture.png", pad_inches=0.0)
plt.close(fig)

# ---------- Fig. 2: Darija recall before vs. after code-switching (+ the fix) ----------
groups = []
for key, name in [("svm", "SVM"), ("arabert", "AraBERT"), ("canine", "CANINE-s"), ("chartf", "Char-TF")]:
    rs = load(f"{R1}/results_{key}*.json")
    groups.append((name, [100 * r["codeswitch"]["ALL"]["recall_original"] for r in rs],
                   [100 * r["codeswitch"]["ALL"]["recall_codeswitched"] for r in rs]))
rs = load(f"{R3}/results_chartf_augmented_s*.json")
groups.append(("Char-TF\n+ aug.", [100 * r["recall_original"] for r in rs], [100 * r["recall_codeswitched"] for r in rs]))

fig, ax = plt.subplots(figsize=(3.45, 2.05))
x = np.arange(len(groups))
sd = lambda v: np.std(v, ddof=1) if len(v) > 1 else 0
for k, (off, col, lab) in enumerate([(-0.2, "#3a3a3a", "Original Darija"), (0.2, "#a6a6a6", "Code-switched")]):
    vals = [g[1 + k] for g in groups]
    m = [np.mean(v) for v in vals]
    ax.bar(x + off, m, 0.38, yerr=[sd(v) for v in vals], capsize=1.8, color=col, label=lab, error_kw={"lw": 0.7})
    for xi, mi in zip(x + off, m):
        ax.text(xi, 51.5, f"{mi:.1f}", ha="center", va="bottom", fontsize=5.6, rotation=90, color="white" if k == 0 else "black")
ax.axvline(3.5, color="0.5", lw=0.6, ls="--")
ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=6.8)
ax.set_ylim(50, 100); ax.set_ylabel("Darija recall (%)")
ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower left", bbox_to_anchor=(0, 0.98))
plt.tight_layout()
plt.savefig("fig2_codeswitch_recall.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("figures written")
