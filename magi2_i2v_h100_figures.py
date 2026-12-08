"""H100 image-to-video figures for #2140, in the style of #2139's H100 figures.

    python magi2_i2v_h100_figures.py <round-3 results dir> <out dir>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SERIES = ["#257de0", "#f47230"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.linewidth": 1,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
})
FPS = 12.5


def clean(ax, grid_axis="y"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def ssim(a, b):
    """SSIM on luma, 11x11 Gaussian window (sigma 1.5), as in #2140's B200 similarity figure."""
    a, b = (x.astype(np.float64) @ np.array([0.299, 0.587, 0.114]) for x in (a, b))
    f = lambda x: gaussian_filter(x, 1.5, truncate=3.5)
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a**2, f(b * b) - mu_b**2, f(a * b) - mu_a * mu_b
    c1, c2 = 2.55**2, 7.65**2
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    return float(m[5:-5, 5:-5].mean())


cmp = {k: json.load(open(R / f"{f}.json")) for k, f in (("vs_sandai", "cmp_B4i"), ("rerun", "cmp_B4i_floor"))}
frames = {k: np.load(R / p) for k, p in (("sandai", "A4_official_i2v/decoded_frames.npz"),
                                          ("fv", "B4i_fv_i2v_inj/req0/decoded_frames.npz"),
                                          ("fv_rerun", "B4i_fv_i2v_inj/req1/decoded_frames.npz"))}
idx = frames["fv"]["index"]
t = idx / FPS
pair_ssim = {
    "vs_sandai": [ssim(a, b) for a, b in zip(frames["fv"]["frames"], frames["sandai"]["frames"])],
    "rerun": [ssim(a, b) for a, b in zip(frames["fv"]["frames"], frames["fv_rerun"]["frames"])],
}
labels = {
    "vs_sandai": "FastVideo vs SandAI, same noise, prompt embeddings and image conditioning",
    "rerun": "FastVideo vs a FastVideo rerun, same inputs (run-to-run floor)",
}

# ---------------------------------------------------------------- 1. parity
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
vals = {k: (v["outputs.video"]["rel_l2"], v["outputs.audio"]["rel_l2"]) for k, v in cmp.items()}
top = max(max(v) for v in vals.values()) * 1.22
ax1.set_ylim(0, top * 100)
ax1.set_xlim(-0.6, 1.6)
w = 0.3
for i, key in enumerate(("vs_sandai", "rerun")):
    for j, val in enumerate(vals[key]):
        x = j + (i - 0.5) * (w + 0.03)
        ax1.bar(x, val * 100, w, color=SERIES[i], ec="none")
        ax1.text(x, val * 100 + top * 1.5, f"{val * 100:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT)
ax1.set_xticks([0, 1], ["Video latents", "Audio latents"])
ax1.set_title("After 100 steps", loc="left", fontsize=12, color=TEXT, pad=8)
ax1.set_ylabel("Relative L2 difference of final latents (%)")
clean(ax1)

for i, key in enumerate(("vs_sandai", "rerun")):
    ax2.plot(t, pair_ssim[key], color=SERIES[i], lw=2, solid_joinstyle="round", solid_capstyle="round")
    ax2.plot(t, pair_ssim[key], "o", color=SERIES[i], ms=6, mec="white", mew=1.5)
ax2.set_ylim(0, 1.02)
ax2.set_xlim(-0.3, 10.2)
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("SSIM between the two videos")
ax2.set_title("Decoded frames (SandAI: Turbo VAE; FastVideo: Wan2.2 VAE)", loc="left", fontsize=12, color=TEXT,
              pad=8)
clean(ax2)
handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in SERIES]
fig.legend(handles, [labels[k] for k in ("vs_sandai", "rerun")], loc="lower center", ncol=1, frameon=False,
           bbox_to_anchor=(0.5, -0.2), fontsize=10)
fig.suptitle("H100 image to video: FastVideo is as close to SandAI as to itself", x=0.01, ha="left", fontsize=13,
             fontweight="bold")
fig.text(0.01, 0.905, "4x H100 94 GB, the release's sample_000 image and caption, seed 42, 100 steps. "
         "Each line or bar is one pair of runs.", fontsize=10, color=TEXT2)
fig.subplots_adjust(top=0.78, wspace=0.3)
fig.savefig(OUT / "magi2_i2v_h100_parity.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 2. frames
cols = [0, 2, 4, 6, 7]  # of the eight saved frames: 0, 2.8, 5.7, 8.5, 9.9 s
rows = [("SandAI", "sandai"), ("FastVideo", "fv"), ("FastVideo rerun", "fv_rerun")]
fig, axes = plt.subplots(len(rows), len(cols), figsize=(16, 6.3))
fig.subplots_adjust(left=0.06, right=0.995, top=0.86, bottom=0.005, wspace=0.03, hspace=0.06)
for r, (name, key) in enumerate(rows):
    for c, k in enumerate(cols):
        ax = axes[r, c]
        ax.imshow(frames[key]["frames"][k])
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        if r == 0:
            ax.set_title(f"{t[k]:.1f} s", fontsize=11, color=TEXT2, loc="left", pad=3)
    axes[r, 0].set_ylabel(name, fontsize=11, color=TEXT, rotation=90, labelpad=8)
fig.suptitle("H100 image to video: SandAI and FastVideo from the same noise, prompt and image", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.text(0.01, 0.915, "Decoded frames before video encoding, 896x512. SandAI decodes with its Turbo VAE, FastVideo "
         "with the Wan2.2 VAE.", fontsize=10, color=TEXT2)
fig.savefig(OUT / "magi2_i2v_h100_frames.jpg", facecolor="white", dpi=100, pil_kwargs={"quality": 88})
plt.close(fig)

print(json.dumps({k: [round(x, 3) for x in v] for k, v in pair_ssim.items()}))
