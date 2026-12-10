"""Time FastVideo's MAGI-2 Turbo VAE 1080p decode alone on one GPU.

    python decode_bench.py <fv-1080p checkout> <converted repo>/turbo_vae <mode> [runs]

<mode>: ``default`` (cuDNN heuristics, as FastVideo runs it) or ``benchmark`` (``torch.backends.cudnn.benchmark =
True``: the first decode autotunes every convolution shape, 359 s on a B200 against 17 s by default; later runs reuse
the choices). Without cuDNN the convolutions need over 120 GiB, so that is not a mode. Loads the decoder file
directly, so it needs only torch and safetensors, not the fastvideo package: it also runs in SandAI's container.
Prints the versions, each decode's time and peak memory, and the top CUDA kernels of one decoder call.
"""
import importlib.util
import json
import os
import sys
import time

import torch

checkout, weights, mode = sys.argv[1], sys.argv[2], sys.argv[3]
runs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
if mode == "benchmark":
    torch.backends.cudnn.benchmark = True
elif mode != "default":
    raise SystemExit(f"unknown mode {mode}")

try:
    import importlib.metadata as md
    cudnn_wheels = {d.metadata["Name"]: d.version for d in md.distributions() if "cudnn" in d.metadata["Name"].lower()}
except Exception:  # noqa: BLE001
    cudnn_wheels = {}
print("DECODE_BENCH env",
      json.dumps({
          "mode": mode,
          "torch": torch.__version__,
          "cuda": torch.version.cuda,
          "cudnn": torch.backends.cudnn.version(),
          "cudnn_wheels": cudnn_wheels,
          "gpu": torch.cuda.get_device_name(0),
          "cpus": len(os.sched_getaffinity(0)),
          "cudnn_benchmark": torch.backends.cudnn.benchmark,
          "cudnn_enabled": torch.backends.cudnn.enabled,
          "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
      }),
      flush=True)

spec = importlib.util.spec_from_file_location("magi2_turbo_vae",
                                              os.path.join(checkout, "fastvideo/models/vaes/magi2_turbo_vae.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
vae = module.Magi2TurboVAE.from_pretrained(weights).to("cuda")
# The 1080p refiner latent: 63 latent frames of 68 x 120 -> 249 frames of 1088 x 1920.
z = torch.randn(1, 48, 63, 68, 120, generator=torch.Generator().manual_seed(0)).to("cuda", torch.bfloat16)

for r in range(runs):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.no_grad():
        out = vae.decode(z)
    torch.cuda.synchronize()
    print(
        f"DECODE_BENCH mode={mode} run={r} decoded {tuple(out.shape)} in {time.perf_counter() - started:.1f} s, "
        f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
        f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB",
        flush=True)
    del out

# One decoder call on the first chunk (as decode() makes it), profiled.
from torch.profiler import ProfilerActivity, profile  # noqa: E402

chunk = z[:, :, :vae.first_chunk_size + 1]
with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
    vae.decoder(chunk, is_first_chunk=True)
    torch.cuda.synchronize()
print(f"DECODE_BENCH mode={mode} top kernels of one first-chunk decoder call:", flush=True)
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=90), flush=True)
