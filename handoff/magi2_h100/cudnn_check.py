# SPDX-License-Identifier: Apache-2.0
"""Run one cuDNN-backed op the MAGI-2 pipeline uses, on one GPU, and print CUDNN_CHECK lines.

Usage: python cudnn_check.py <test>

Tests (each in its own process, so a crash names the op that crashed):
  conv1d        Qwen3.5-27B's Gated DeltaNet depthwise conv (10240 channels, kernel 4), bf16
  sdpa          causal SDPA at Qwen3.5-27B's attention shape (24 heads x 256), default backend choice
  sdpa_cudnn    non-causal SDPA at the DiT shape, forced to PyTorch's cuDNN attention backend
  sdpa_dit      non-causal SDPA at the MAGI-2 DiT shape (24 heads x 128), default backend choice
  conv3d        a Turbo VAE-like conv3d (bf16, 256 channels, kernel 3)

A fatal signal prints the Python stack (faulthandler) before the process dies.
"""

import faulthandler
import json
import sys
import time

faulthandler.enable(all_threads=True)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

test = sys.argv[1]
dev = torch.device("cuda", 0)
bf16 = torch.bfloat16
print("CUDNN_CHECK env",
      json.dumps({
          "test": test,
          "torch": torch.__version__,
          "cuda": torch.version.cuda,
          "cudnn": torch.backends.cudnn.version(),
          "gpu": torch.cuda.get_device_name(dev),
      }),
      flush=True)


def conv1d() -> None:
    conv = torch.nn.Conv1d(10240, 10240, 4, groups=10240, padding=3, bias=False).to(dev, bf16)
    for length in (429, 537, 1024, 7000):
        conv(torch.randn(1, 10240, length, device=dev, dtype=bf16))
        torch.cuda.synchronize()
        print(f"CUDNN_CHECK conv1d length={length} ok", flush=True)


def _sdpa(heads: int, dim: int, causal: bool, lengths, force_cudnn: bool) -> None:
    from contextlib import nullcontext

    from torch.nn.attention import SDPBackend, sdpa_kernel
    for length in lengths:
        q, k, v = (torch.randn(1, heads, length, dim, device=dev, dtype=bf16) for _ in range(3))
        try:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]) if force_cudnn else nullcontext():
                F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        except RuntimeError as err:
            if force_cudnn and "No available kernel" in str(err):
                print(f"CUDNN_CHECK sdpa forced cuDNN: no kernel for dim={dim} (not a crash)", flush=True)
                return
            raise
        torch.cuda.synchronize()
        print(f"CUDNN_CHECK sdpa heads={heads} dim={dim} causal={causal} length={length} ok", flush=True)


def conv3d() -> None:
    conv = torch.nn.Conv3d(256, 256, 3, padding=1).to(dev, bf16)
    conv(torch.randn(1, 256, 4, 136, 240, device=dev, dtype=bf16))
    torch.cuda.synchronize()
    print("CUDNN_CHECK conv3d ok", flush=True)


tests = {
    "conv1d": conv1d,
    "sdpa": lambda: _sdpa(24, 256, True, (429, 537, 4096), False),
    "sdpa_cudnn": lambda: _sdpa(24, 128, False, (4096, 16384), True),
    "sdpa_dit": lambda: _sdpa(24, 128, False, (4096, 16384), False),
    "conv3d": conv3d,
}
started = time.perf_counter()
tests[test]()
print(f"CUDNN_CHECK {test} done in {time.perf_counter() - started:.1f} s", flush=True)
