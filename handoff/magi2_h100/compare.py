"""Compare an official_dump.py run with a fastvideo_dump.py run (or two FastVideo runs, for the floor).

    python compare.py dumps/official_s2 dumps/fastvideo_s2 [--json out.json]

Compares every tensor present on both sides in ``inputs.pt``, ``outputs.pt``, ``refiner_inputs.pt`` and
``refiner_outputs.pt`` (missing files are skipped), and the PSNR of ``decoded_frames.npz``.
"""

import argparse
import json
import os

import numpy as np
import torch

PARTS = ("inputs", "outputs", "refiner_inputs", "refiner_outputs")


def _flat(x: torch.Tensor) -> torch.Tensor:
    # Drop leading batch dims of size 1 so [1, L, D] and [L, D] line up.
    while x.dim() > 2 and x.shape[0] == 1:
        x = x[0]
    return x.double()


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = _flat(a), _flat(b)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    diff = a - b
    return {
        "shape": list(a.shape),
        "exact": bool(torch.equal(a, b)),
        "max_abs": diff.abs().max().item(),
        "rel_l2": (diff.norm() / b.norm().clamp_min(1e-12)).item(),
        "cosine": torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
    }


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64))**2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def frame_stats(fv_path: str, off_path: str) -> dict:
    fv, off = np.load(fv_path), np.load(off_path)
    if fv["frames"].shape != off["frames"].shape:
        return {"shape_mismatch": [list(fv["frames"].shape), list(off["frames"].shape)]}
    if not np.array_equal(fv["index"], off["index"]):
        return {"index_mismatch": [fv["index"].tolist(), off["index"].tolist()]}
    a, b = fv["frames"], off["frames"]
    per_frame = [_psnr(x, y) for x, y in zip(a, b, strict=False)]
    return {
        "shape": list(a.shape),
        "index": fv["index"].tolist(),
        "identical": bool(np.array_equal(a, b)),
        "psnr_db": round(_psnr(a, b), 2),
        "min_frame_psnr_db": round(min(per_frame), 2),
        "per_frame_psnr_db": [round(p, 2) for p in per_frame],
        "max_abs": int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("official")
    parser.add_argument("fastvideo")
    parser.add_argument("--json")
    args = parser.parse_args()
    report = {}
    for part in PARTS:
        off_path, fv_path = f"{args.official}/{part}.pt", f"{args.fastvideo}/{part}.pt"
        if not (os.path.exists(off_path) and os.path.exists(fv_path)):
            continue
        off = torch.load(off_path, map_location="cpu")
        fv = torch.load(fv_path, map_location="cpu")
        for key in fv:
            if key in off:
                report[f"{part}.{key}"] = stats(fv[key], off[key])
    off_frames, fv_frames = f"{args.official}/decoded_frames.npz", f"{args.fastvideo}/decoded_frames.npz"
    if os.path.exists(off_frames) and os.path.exists(fv_frames):
        report["decoded_frames"] = frame_stats(fv_frames, off_frames)
    if not report:
        raise SystemExit("nothing to compare: no dump file is present in both directories")
    width = max(len(k) for k in report)
    for key, value in report.items():
        if "shape_mismatch" in value:
            print(f"{key:<{width}}  SHAPE MISMATCH fastvideo={value['shape_mismatch'][0]} "
                  f"official={value['shape_mismatch'][1]}")
        elif "index_mismatch" in value:
            print(f"{key:<{width}}  FRAME INDEX MISMATCH fastvideo={value['index_mismatch'][0]} "
                  f"official={value['index_mismatch'][1]}")
        elif key == "decoded_frames":
            print(f"{key:<{width}}  identical={value['identical']!s:<5}  psnr={value['psnr_db']:.2f} dB  "
                  f"min_frame={value['min_frame_psnr_db']:.2f} dB  max_abs={value['max_abs']}  "
                  f"frames={value['index']}  shape={value['shape']}")
        else:
            print(f"{key:<{width}}  exact={value['exact']!s:<5}  rel_l2={value['rel_l2']:.3e}  "
                  f"max_abs={value['max_abs']:.3e}  cosine={value['cosine']:.6f}  shape={value['shape']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
