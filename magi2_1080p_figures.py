"""Figures for the MAGI-2 1080p refiner PR (2/3). Style matches #2139's and #2140's figures.

argv: refined.mp4 preview_540p.mp4 gpu_mem.csv stages.json out_dir sharpness.npz
"""
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REFINED, PREVIEW, GPU_CSV, STAGES = (Path(p) for p in sys.argv[1:5])
OUT = Path(sys.argv[5])
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#2a9d6f", "#8a5cd6"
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


def titles(fig, title, subtitle, y=0.985):
    fig.text(0.012, y, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.012, y - 0.36 / fig.get_figheight(), subtitle, fontsize=11, color=INK2, va="top")


def frame(path: Path, t: float, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"],
                         check=True,
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3)


# 1. Preview (540p, 12.5 fps) and refined (1080p, 25 fps) frames at the same times, and a crop at full size.
times = [0.5, 3.0, 6.0, 9.5]
pre = [frame(PREVIEW, t, 896, 512) for t in times]
ref = [frame(REFINED, t, 1920, 1088) for t in times]
fig, axes = plt.subplots(2, 4, figsize=(16, 5.6))
fig.subplots_adjust(left=0.035, right=0.995, top=0.83, bottom=0.005, wspace=0.03, hspace=0.1)
for k, t in enumerate(times):
    for row, img in ((0, pre[k]), (1, ref[k])):
        ax = axes[row, k]
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        if row == 0:
            ax.set_title(f"{t:.1f} s", fontsize=11, color=INK2, loc="left", pad=3)
axes[0, 0].set_ylabel("540p preview\n896x512", fontsize=10.5, color=INK)
axes[1, 0].set_ylabel("1080p refined\n1920x1088", fontsize=10.5, color=INK)
titles(fig, "1080p: the refiner keeps the preview's shot and adds detail",
       "MAGI-2 Preview T2V, the release's example caption, seed 42, full weights on 2x B200. Top: #2139's 540p "
       "output; bottom: this PR's 1080p output (a separate run).")
fig.savefig(OUT / "magi2_1080p_frames.jpg", dpi=100, pil_kwargs={"quality": 88})
plt.close(fig)

# Crop at the refined video's native pixels: the cup and hand at 6 s, 640x360.
t = 0.5
y0, x0, ch, cw = 0, 780, 360, 640
crop_ref = frame(REFINED, t, 1920, 1088)[y0:y0 + ch, x0:x0 + cw]
p = frame(PREVIEW, t, 896, 512)
sy, sx = 512 / 1088, 896 / 1920
crop_pre = p[round(y0 * sy):round((y0 + ch) * sy), round(x0 * sx):round((x0 + cw) * sx)]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.75))
fig.subplots_adjust(left=0.005, right=0.995, top=0.8, bottom=0.005, wspace=0.02)
for ax, img, label in ((axes[0], crop_pre, "540p preview, upscaled for display"), (axes[1], crop_ref,
                                                                                    "1080p refined, native pixels")):
    ax.imshow(img, interpolation="bicubic")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(label, fontsize=11, color=INK2, loc="left", pad=3)
titles(fig, "Detail at 0.5 s: a 640x360 region of the 1080p frame, at its native pixels",
       "Left: the matching 299x169 region of the 540p preview. Right: the refined output, 1:1 (a separate run, so poses differ slightly).")
fig.savefig(OUT / "magi2_1080p_crop.jpg", dpi=100, pil_kwargs={"quality": 90})
plt.close(fig)

# 2. Where the time goes, and memory on each GPU over the request.
stages = json.loads(STAGES.read_text())
segments = [(name, s) for name, s in stages["segments"]]
colors = {
    "Load": "#c9c9c9",
    "Prompt encoding": "#9cc4f2",
    "Preview, 100 steps": BLUE,
    "Swap to refiner": ORANGE,
    "Refiner, 5 steps": GREEN,
    "Swap back": ORANGE,
    "Turbo VAE decode": PURPLE,
    "Audio decode + save": "#bfa5ea",
}
rows = []
with GPU_CSV.open() as f:
    for r in csv.reader(f):
        rows.append((datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f"), int(r[1]), int(r[2].split()[0])))
t0 = datetime.strptime(stages["request_start"], "%Y/%m/%d %H:%M:%S.%f")

fig = plt.figure(figsize=(15, 7.4))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 3.2], hspace=0.32, left=0.07, right=0.985, top=0.83, bottom=0.08)
ax_t = fig.add_subplot(gs[0])
ax_m = fig.add_subplot(gs[1])
left = 0.0
total = sum(s for n, s in segments if n != "Load")
for name, s in segments:
    if name == "Load":
        continue
    ax_t.barh(0, s, left=left, height=0.6, color=colors[name], edgecolor="white", linewidth=1.5)
    if s / total > 0.04:
        ax_t.text(left + s / 2, 0, f"{name.replace('Swap to refiner', 'Swap')}\n{s:.0f} s", ha="center", va="center", fontsize=9.5,
                  color="white" if name.startswith(("Preview", "Refiner", "Turbo")) else INK)
    left += s
ax_t.set_xlim(0, total)
ax_t.set_yticks([])
ax_t.spines["left"].set_visible(False)
ax_t.set_xlabel("Seconds into the request")
ax_t.set_title(f"Request: {total / 60:.1f} min ({stages['load_s']:.0f} s load before it)", fontsize=11.5, color=INK,
               loc="left", pad=6)

for gpu, color in ((0, BLUE), (1, ORANGE)):
    t = [(ts - t0).total_seconds() for ts, g, _ in rows if g == gpu]
    m = [mib / 1024 for _, g, mib in rows if g == gpu]
    ax_m.plot(t, m, color=color, linewidth=1.8, label=f"GPU {gpu} (nvidia-smi)")
for name, start, end, gib in stages["allocated"]:
    ax_m.plot([start, end], [gib, gib], color=INK, linewidth=2.2, solid_capstyle="butt")
    ax_m.text((start + end) / 2, gib + 2.5, f"{gib:.1f}", ha="center", fontsize=10, color=INK)
ax_m.plot([], [], color=INK, linewidth=2.2, label="Peak allocated by PyTorch, rank 0, per stage")
ax_m.axhline(stages["device_gib"], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
ax_m.text(2, stages["device_gib"] + 1.5, f"B200 capacity {stages['device_gib']:.0f} GiB", fontsize=9.5, color=INK2)
ax_m.set_xlim(0, total)
ax_m.set_ylim(0, stages["device_gib"] * 1.1)
ax_m.set_ylabel("GiB")
ax_m.set_xlabel("Seconds into the request")
ax_m.yaxis.grid(True, color=GRID)
ax_m.set_axisbelow(True)
ax_m.legend(loc="lower right", frameon=False, fontsize=10)
titles(fig, stages["title"], stages["subtitle"])
fig.savefig(OUT / "magi2_1080p_timing.png", dpi=100)
plt.close(fig)

# 3. High-frequency content per frame (variance of the Laplacian of luma at 1920x1088).
sharp = np.load(sys.argv[6])
ref_s, pre_s = sharp["refined"], sharp["preview"]
ratio = np.median(ref_s) / np.median(pre_s)
fig, ax = plt.subplots(figsize=(14, 4.6))
fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.14)
ax.yaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
ax.plot(np.arange(len(pre_s)) / 12.5, pre_s * 1e4, color=BLUE, linewidth=2, label="540p preview, bicubic to 1920x1088")
ax.plot(np.arange(len(ref_s)) / 25, ref_s * 1e4, color=ORANGE, linewidth=2, label="1080p refined")
ax.set_xlim(0, 10)
ax.set_ylim(0, None)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Laplacian variance (x1e-4)")
ax.legend(loc="upper left", frameon=False, fontsize=10.5)
titles(fig, f"Fine detail: {ratio:.1f}x the high-frequency energy of the upscaled preview",
       "Variance of the Laplacian of each frame's luma at 1920x1088 (higher = more fine detail), "
       f"medians {np.median(ref_s) * 1e4:.2f} vs {np.median(pre_s) * 1e4:.2f}. Separate runs, same seed and caption.")
fig.savefig(OUT / "magi2_1080p_sharpness.png", dpi=100)
plt.close(fig)
print("ok")
