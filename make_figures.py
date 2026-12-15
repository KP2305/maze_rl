"""Generates every figure in the report from the project's result files.
Run from this folder:  python make_figures.py   (writes to figures_report/)
Numbers for the three final studies come from their printed summary tables."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

OUT = os.environ.get("FIG_OUT", "figures_report")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL = 3.3   # one AAAI column, inches
WIDE = 7.0  # both columns
C = {"Q-learning": "#555555", "Dyna-Last": "#d62728", "Dyna-All": "#1f77b4",
     "Dyna-Window-5": "#9467bd", "Dyna-Q+": "#2ca02c"}
QSTYLE = dict(color=C["Q-learning"], ls=(0, (3, 2)), zorder=5)
rng = np.random.default_rng(0)


def boot(x, n=2000):
    x = np.asarray(x, float)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


# ---------------- Maze images (rendered by MiniGrid itself) ----------------
def render_mazes():
    import gymnasium as gym
    import minigrid  # noqa: F401  (registers the environments)
    jobs = [("MiniGrid-SimpleCrossingS9N1-v0", 0, "env_s9"), ("MiniGrid-SimpleCrossingS11N5-v0", 0, "env_s11"),
            ("MiniGrid-LavaCrossingS9N1-v0", 0, "env_lava9"), ("MiniGrid-Empty-16x16-v0", 0, "env_empty16"),
            ("MiniGrid-FourRooms-v0", 0, "env_fourrooms"), ("MiniGrid-SimpleCrossingS9N1-v0", 4, "env_s9_L4"),
            ("MiniGrid-SimpleCrossingS9N1-v0", 5, "env_s9_L5")]
    for env_id, seed, fn in jobs:
        path = os.path.join(OUT, fn + ".png")
        if os.path.exists(path):
            continue
        env = gym.make(env_id, render_mode="rgb_array")
        env.reset(seed=seed)
        Image.fromarray(env.unwrapped.get_frame(highlight=False, tile_size=32)).save(path)


render_mazes()

# ---------------- Figure: the six environments ----------------
imgs = [("env_s9.png", "SimpleCrossing\n9x9"), ("env_s11.png", "SimpleCrossing\n11x11"),
        ("env_lava9.png", "LavaCrossing\n9x9"), ("env_empty16.png", "Empty\n16x16"),
        ("env_fourrooms.png", "FourRooms\n19x19"), (None, "FrozenLake\n8x8")]
fig, axes = plt.subplots(1, 6, figsize=(WIDE, 1.6))
for ax, (fn, title) in zip(axes, imgs):
    if fn:
        ax.imshow(Image.open(os.path.join(OUT, fn)))
    else:
        from gymnasium.envs.toy_text.frozen_lake import MAPS
        col = {"S": "#cfe8f7", "F": "#cfe8f7", "H": "#1b2838", "G": "#2ca02c"}
        for y, row in enumerate(MAPS["8x8"]):
            for x, c in enumerate(row):
                ax.add_patch(plt.Rectangle((x, 7 - y), 1, 1, fc=col[c], ec="white", lw=1))
                if c in "SG":
                    ax.text(x + .5, 7 - y + .5, c, ha="center", va="center", fontsize=7, weight="bold",
                            color="#1b2838" if c == "S" else "white")
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 8)
        ax.set_aspect("equal")
    ax.set_title(title, fontsize=7.5)
    ax.axis("off")
fig.savefig(f"{OUT}/fig_envs.pdf")
plt.close(fig)

# ---------------- Figure: changing maze layouts ----------------
fig, axes = plt.subplots(1, 2, figsize=(COL * 0.85, 1.45))
for ax, (fn, t) in zip(axes, [("env_s9_L4.png", "before the change"), ("env_s9_L5.png", "after 50,000 steps")]):
    ax.imshow(Image.open(os.path.join(OUT, fn)))
    ax.set_title(t, fontsize=7.5)
    ax.axis("off")
fig.savefig(f"{OUT}/fig_change_layouts.pdf")
plt.close(fig)

# ---------------- Figure: deterministic speed-up ----------------
labels = ["Crossing\n9x9", "Crossing\n11x11", "Frozen-\nLake", "Lava\n9x9", "Empty\n16x16"]
q = [13.5, 23, 50.5, 14, 62.5]
d = [3.5, 4, 10, 8, 5]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(COL, 1.9))
b1 = ax.bar(x - 0.2, q, 0.38, color=C["Q-learning"], label="Q-learning")
b2 = ax.bar(x + 0.2, d, 0.38, color=C["Dyna-Last"], label="Dyna-Q (n = 20)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{r.get_height():g}",
                ha="center", va="bottom", fontsize=6.5)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("real steps to learn (thousands)")
ax.set_ylim(0, 72)
ax.legend(frameon=False, loc="upper left")
fig.savefig(f"{OUT}/fig_deterministic.pdf")
plt.close(fig)

# ---------------- Figure: planning-budget sweep ----------------
sw = pd.read_csv("figures_sweep/summary_sweep.csv")
names = {"SimpleCrossingS9N1": "Crossing 9x9", "FrozenLake8x8": "FrozenLake", "Empty16x16": "Empty 16x16"}
dcol = {"SimpleCrossingS9N1": "#1b2838", "FrozenLake8x8": "#e8a33d", "Empty16x16": "#17a2b8"}
fig, axes = plt.subplots(1, 2, figsize=(COL, 2.05))
for task, g in sw.groupby("task"):
    g = g.sort_values("n_planning")
    xs = np.arange(len(g))
    axes[0].plot(xs, g.median_real_steps / 1000, marker="o", ms=3, color=dcol[task], label=names[task])
    axes[1].plot(xs, g.median_total_updates / 1000, marker="o", ms=3, color=dcol[task], label=names[task])
nlab = [str(v) for v in sorted(sw.n_planning.unique())]
for ax, t in zip(axes, ["real steps (thousands)", "total updates (thousands)"]):
    ax.set_yscale("log")
    ax.set_xticks(range(len(nlab)))
    ax.set_xticklabels(nlab, fontsize=6)
    ax.set_title(t)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.supxlabel("planning updates per real step, n", fontsize=8, y=0.02)
fig.tight_layout(w_pad=0.8)
fig.savefig(f"{OUT}/fig_sweep.pdf")
plt.close(fig)

# ---------------- Figure: learning curves under noise ----------------
fs = glob.glob("results_stoch/SimpleCrossingS9N1_noise0.2_L*_n*_a0.1_e0.1_s*.csv")
df = pd.concat([pd.read_csv(f) for f in fs])
fig, ax = plt.subplots(figsize=(COL, 1.9))
for (n, m), lab in [((0, "last"), "Q-learning"), ((20, "last"), "Dyna-Last"), ((20, "counts"), "Dyna-All")]:
    g = df[(df.n_planning == n) & (df.model_type == m)]
    M = g.pivot_table(index=["layout_seed", "seed"], columns="step", values="success_rate").values
    steps = np.array(sorted(g.step.unique())) / 1000
    mu = M.mean(0)
    se = M.std(0, ddof=1) / np.sqrt(len(M))
    kw = QSTYLE if lab == "Q-learning" else dict(color=C[lab])
    ax.plot(steps, mu, lw=1.4, label=f"{lab} ({len(M)} runs)", **kw)
    ax.fill_between(steps, np.clip(mu - 1.96 * se, 0, 1), np.clip(mu + 1.96 * se, 0, 1),
                    color=kw["color"], alpha=0.15, lw=0)
ax.set_xlabel("real steps (thousands)")
ax.set_ylabel("greedy success rate")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, loc="lower right")
fig.savefig(f"{OUT}/fig_noise_curve.pdf")
plt.close(fig)

# ---------------- Figure: three ways Dyna-Last gets worse ----------------
fig, axes = plt.subplots(1, 3, figsize=(WIDE, 1.75))
p = [0, 0.1, 0.2, 0.3]
axes[0].plot(p, [0.85, 0.76, 0.59, 0.44], marker="o", ms=3, color=C["Dyna-Last"], label="Dyna-Last")
axes[0].plot(p, [1.00, 0.99, 1.00, 1.00], marker="o", ms=3, color=C["Dyna-All"], label="Dyna-All")
axes[0].plot(p, [1, 1, 1, 1], lw=1.2, label="Q-learning", **QSTYLE)
axes[0].set_xticks(p)
axes[0].set_xlabel("noise level p")
axes[0].set_title("(a) more noise (n = 20)")
ns = [5, 20, 50]
axes[1].plot(range(3), [0.80, 0.59, 0.42], marker="o", ms=3, color=C["Dyna-Last"], label="Dyna-Last")
axes[1].plot(range(3), [1, 1, 1], marker="o", ms=3, color=C["Dyna-All"], label="Dyna-All")
axes[1].axhline(1.0, lw=1.2, label="Q-learning (n = 0)", **QSTYLE)
axes[1].set_xticks(range(3))
axes[1].set_xticklabels(ns)
axes[1].set_xlabel("planning updates per real step, n")
axes[1].set_title("(b) more planning (p = 0.2)")
ks = ["1\n(Last)", "2", "5", "20", "all\n(All)"]
vals = [0.59, 0.66, 0.94, 1.00, 1.00]
bars = axes[2].bar(range(5), vals, 0.6, color=C["Dyna-Window-5"])
for r, v in zip(bars, vals):
    axes[2].text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
axes[2].set_xticks(range(5))
axes[2].set_xticklabels(ks)
axes[2].set_xlabel("outcomes remembered per (state, action), k")
axes[2].set_title("(c) more memory (p = 0.2, n = 20)")
for ax in axes:
    ax.set_ylim(0, 1.1)
axes[0].set_ylabel("final success")
axes[0].legend(frameon=False, loc="lower left")
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{OUT}/fig_mechanism.pdf")
plt.close(fig)

# ---------------- Figure: gamma and noise severity ----------------
fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
lab = ["Crossing\n9x9", "Crossing\n11x11", "Lava\n9x9", "Empty\n16x16", "FrozenLake\n(slippery)"]
g99 = [0.59, 0.43, 0.43, 0.86, 0.18]
g95 = [1.00, 1.00, 0.94, 1.00, 0.18]
x = np.arange(5)
for off, vals, col, l in [(-0.2, g99, "#f0a8a9", "γ = 0.99"), (0.2, g95, C["Dyna-Last"], "γ = 0.95")]:
    bars = axes[0].bar(x + off, vals, 0.38, color=col, label=l)
    for r, v in zip(bars, vals):
        axes[0].text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=6)
axes[0].set_xticks(x)
axes[0].set_xticklabels(lab)
axes[0].set_ylabel("Dyna-Last final success")
axes[0].set_title("(a) Dyna-Last under noise p = 0.2 (MiniGrid) or slippery ice")
axes[0].set_ylim(0, 1.42)
axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[0].legend(frameon=False, loc="upper center", ncol=2)
pint = [1.00, 0.87, 0.73, 0.60, 0.47]
sev = {"Q-learning": [1.00, 1.00, 1.00, 1.00, 0.93], "Dyna-Last": [1.00, 1.00, 0.99, 0.91, 0.47],
       "Dyna-All": [1.00, 1.00, 1.00, 1.00, 0.96], "Dyna-Window-5": [1.00, 1.00, 1.00, 1.00, 0.84]}
for k, v in sev.items():
    kw = QSTYLE if k == "Q-learning" else dict(color=C[k])
    axes[1].plot(pint, v, marker="o", ms=3, lw=1.3, label=k, **kw)
axes[1].invert_xaxis()
axes[1].set_xticks(pint)
axes[1].set_xticklabels([f"{v:.2f}\n(p={p:g})" for v, p in zip(pint, [0, 0.2, 0.4, 0.6, 0.8])])
axes[1].set_xlabel("probability the intended move happens")
axes[1].set_ylabel("final success")
axes[1].set_ylim(0.3, 1.05)
axes[1].set_title("(b) heavier noise at γ = 0.95, Crossing 9x9")
axes[1].legend(frameon=False, loc="lower left")
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{OUT}/fig_gamma_severity.pdf")
plt.close(fig)

# ---------------- Figure: memory dial on slippery FrozenLake ----------------
ks = ["1\n(Last)", "2", "5", "20", "50", "200", "all\n(All)"]
mean = [0.18, 0.30, 0.39, 0.46, 0.51, 0.50, 0.54]
lo = [0.14, 0.26, 0.36, 0.44, 0.48, 0.47, 0.52]
hi = [0.22, 0.34, 0.42, 0.49, 0.54, 0.52, 0.55]
fig, ax = plt.subplots(figsize=(COL, 1.7))
ax.errorbar(range(7), mean, yerr=[np.subtract(mean, lo), np.subtract(hi, mean)], marker="o", ms=3,
            capsize=2, color=C["Dyna-Window-5"], label="Dyna-Q, memory k (n = 20)")
ax.axhline(0.54, lw=1.2, label="Q-learning", **QSTYLE)
ax.set_xticks(range(7))
ax.set_xticklabels(ks)
ax.set_xlabel("outcomes remembered per (state, action), k")
ax.set_ylabel("final success")
ax.set_ylim(0, 0.65)
ax.legend(frameon=False, loc="lower right")
fig.savefig(f"{OUT}/fig_fldial.pdf")
plt.close(fig)
print("figures written to", OUT)
