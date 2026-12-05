"""Figures for the MAGI-2 image-to-video PR (#2140). Style matches #2139's figures."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import spectrogram

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

d = np.load(D / "i2v_data.npz")
ssim, psnr, frames, idx, ref = d["ssim"], d["psnr"], d["frames"], d["frame_idx"], d["ref"]
fps = 12.5
VAE_RT_SSIM, VAE_RT_PSNR = 0.978, 42.3


def titles(fig, title, subtitle, y=0.985):
    # The subtitle sits a fixed 0.36 in below the title, whatever the figure height.
    fig.text(0.012, y, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.012, y - 0.36 / fig.get_figheight(), subtitle, fontsize=11, color=INK2, va="top")


# 1. Contact sheet: the input, then a frame about every second.
beats = {
    0: "first frame",
    12: "walking the path",
    25: "",
    38: "",
    50: "canopy thins",
    62: "ocean appears",
    75: "pushing the branches",
    88: "",
    100: "backlit reveal",
    112: "cut: close-up",
    124: "",
}
fig, axes = plt.subplots(3, 4, figsize=(16, 7.9))
fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.005, wspace=0.03, hspace=0.16)
tiles = [("Input image", ref)] + [(f"{i / fps:.1f} s" + (f"  ·  {beats[int(i)]}" if beats[int(i)] else ""), f)
                                  for i, f in zip(idx, frames)]
for ax, (label, img) in zip(axes.flat, tiles):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(label == "Input image")
        side.set_color(INK)
        side.set_linewidth(2)
    ax.set_title(label, fontsize=11, color=INK if label == "Input image" else INK2, loc="left", pad=3)
titles(fig, "Image to video: the clip starts from the input and follows the caption",
       "MAGI-2 Preview 540p, the release's sample_000 image and caption, 100 steps, seed 42, full weights on 2x B200.")
fig.savefig(OUT / "magi2_i2v_frames.jpg", dpi=100, pil_kwargs={"quality": 88})
plt.close(fig)

# 2. Similarity of each frame to the input image.
t = np.arange(len(ssim)) / fps
fig, ax = plt.subplots(figsize=(14, 5))
fig.subplots_adjust(left=0.06, right=0.98, top=0.8, bottom=0.13)
ax.yaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.axhline(VAE_RT_SSIM, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)))
ax.text(10.0, VAE_RT_SSIM - 0.015, f"VAE encode + decode of the input: {VAE_RT_SSIM:.2f}  (ceiling for an exact copy)",
        ha="right", va="top", fontsize=10, color=INK2)
ax.plot(t, ssim, color=BLUE, linewidth=2)
ax.plot([0], [ssim[0]], "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2)
ax.annotate(f"first frame {ssim[0]:.2f}  (PSNR {psnr[0]:.1f} dB)", (0, ssim[0]), xytext=(10, 8),
            textcoords="offset points", fontsize=10.5, color=INK)
for x, label in [(5.0, "ocean revealed"), (8.0, "cut to close-up")]:
    ax.axvline(x, color=GRID, linewidth=1.5)
    ax.text(x + 0.08, 0.06, label, fontsize=10, color=INK2)
ax.set_xlim(-0.12, 10)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Time (s)")
ax.set_ylabel("SSIM to the input image")
titles(fig, "First frame: the input's scene, regenerated rather than copied",
       "SSIM (luma, 11x11 Gaussian) of every frame against the input image at 896x512; it falls as the camera leaves "
       "the forest.")
fig.savefig(OUT / "magi2_i2v_similarity.png", dpi=100)
plt.close(fig)

# 3. Audio: spectrogram under the caption's audio events.
audio = d["audio"].mean(0)
sr = int(d["sr"])
f, tt, sxx = spectrogram(audio, fs=sr, nperseg=2048, noverlap=1536, window="hann")
keep = f <= 12000
db = 10 * np.log10(sxx[keep] + 1e-12)
db = np.clip(db, db.max() - 80, db.max())
events = [
    ("footsteps", 0.0, 5.0),
    ("wind builds", 3.0, 8.0),
    ("ocean waves", 4.0, 10.0),
    ("branch sweep", 5.0, 6.5),
    ("deep breath", 8.0, 9.5),
    ("seagulls", 8.5, 10.0),
]
fig = plt.figure(figsize=(14, 6.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 3], hspace=0.08, left=0.075, right=0.98, top=0.83, bottom=0.1)
ax_e = fig.add_subplot(gs[0])
ax_s = fig.add_subplot(gs[1], sharex=ax_e)
for row, (name, a, b) in enumerate(events):
    ax_e.barh(row, b - a, left=a, height=0.62, color="#d9e8fa", edgecolor="white", linewidth=2)
    ax_e.text(a + 0.06, row, name, va="center", fontsize=9.5, color=INK)
ax_e.set_ylim(len(events) - 0.4, -0.6)
ax_e.set_yticks([])
ax_e.tick_params(axis="x", labelbottom=False, length=0)
ax_e.spines["left"].set_visible(False)
ax_e.spines["bottom"].set_visible(False)
ax_e.text(-0.08, (len(events) - 1) / 2, "Caption's\naudio events", ha="right", va="center", fontsize=10,
          color=INK2)
cmap = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#9cc4f2", BLUE, "#0b2f5c"])
ax_s.pcolormesh(tt, f[keep] / 1000, db, cmap=cmap, shading="auto", rasterized=True)
ax_s.set_xlim(0, 10)
ax_s.set_ylabel("Frequency (kHz)")
ax_s.set_xlabel("Time (s)")
for x in (5.0, 8.0):
    ax_s.axvline(x, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
ax_s.text(8.05, 11.3, "cut", fontsize=9.5, color=INK2)
titles(fig, "Audio: generated sound follows the caption's timeline",
       "Spectrogram of the generated 44.1 kHz track (darker = louder, 80 dB range). Regular footstep transients "
       "stop at about 5 s; near-silence at the 8 s cut.", y=0.975)
fig.savefig(OUT / "magi2_i2v_audio.png", dpi=100)
plt.close(fig)

# 4. Cost of the image block: three measures, one panel each.
panels = [
    ("Seconds per denoising step", [10.2, 10.82], "{:.1f} s"),
    ("Peak allocated by PyTorch (GiB)", [139.7, 140.9], "{:.1f}"),
    ("Peak in use, nvidia-smi (GiB)", [148.7, 151.4], "{:.1f}"),
]
labels = ["Text to video (#2139)", "Image to video (this PR)"]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
fig.subplots_adjust(left=0.13, right=0.985, top=0.7, bottom=0.08, wspace=0.08)
for k, (ax, (name, values, fmt)) in enumerate(zip(axes, panels)):
    bars = ax.barh([1, 0], values, height=0.56, color=[BLUE, ORANGE], edgecolor="white", linewidth=2)
    for bar, v in zip(bars, values):
        ax.text(v + max(values) * 0.015, bar.get_y() + bar.get_height() / 2, fmt.format(v), ha="left",
                va="center", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(values) * 1.16)
    ax.set_title(name, fontsize=11.5, color=INK, loc="left", pad=6)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(labels if k == 0 else ["", ""], fontsize=10.5, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
titles(fig, "Cost of the image block: +2.9% tokens, +6% time per step, +1.2 GiB peak allocation",
       "2x B200, 540p, 100 steps with CFG. The image adds 1,681 tokens to each CFG half "
       "(121,010 tokens per step instead of 117,632).", y=0.97)
fig.savefig(OUT / "magi2_i2v_cost.png", dpi=100)
plt.close(fig)
print("ok")
