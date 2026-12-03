"""Compare an official_dump.py run with a fastvideo_dump.py run.

    python compare.py dumps/official_s2 dumps/fastvideo_s2 [--json out.json]
"""

import argparse
import json

import torch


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("official")
    parser.add_argument("fastvideo")
    parser.add_argument("--json")
    args = parser.parse_args()
    report = {}
    for part in ("inputs", "outputs"):
        off = torch.load(f"{args.official}/{part}.pt", map_location="cpu")
        fv = torch.load(f"{args.fastvideo}/{part}.pt", map_location="cpu")
        for key in fv:
            if key in off:
                report[f"{part}.{key}"] = stats(fv[key], off[key])
    width = max(len(k) for k in report)
    for key, value in report.items():
        if "shape_mismatch" in value:
            print(f"{key:<{width}}  SHAPE MISMATCH fastvideo={value['shape_mismatch'][0]} "
                  f"official={value['shape_mismatch'][1]}")
        else:
            print(f"{key:<{width}}  exact={value['exact']!s:<5}  rel_l2={value['rel_l2']:.3e}  "
                  f"max_abs={value['max_abs']:.3e}  cosine={value['cosine']:.6f}  shape={value['shape']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
