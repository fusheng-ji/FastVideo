# MAGI-2 H100: round 3c (why the Turbo VAE decode is slow)

Round 3b, attempt 3 passed. Both 1080p runs finished, and the PR 2 fixes worked: the main process held only its
520 MiB CUDA context throughout, request 1 reloaded the preview in 1.6 s and fit. The parity results:

| Comparison | Result |
|---|---|
| Refiner on SandAI's inputs (`cmp_D3b`) | rel_l2 4.287e-3, cosine 0.999991, as in round 3; frames 55.81 dB PSNR |
| Refiner and decode, FastVideo vs its rerun (`cmp_D3b_floor`) | bit-identical (the refiner is dense) |
| End to end (`cmp_E3` vs `cmp_E3_floor`) | preview video 0.375 vs 0.254, refiner output 0.404 vs 0.286 |

One problem is left: **the Turbo VAE decode takes about 9 minutes per request on H100**, against 17 s for the same
decode on a B200 and about a minute for SandAI's whole decode on H100. Worker 0 sat at 68 GB through it, so memory
was not short; the stack dumps were inside the decoder's convolution blocks. The likely cause is the cuDNN build: the
FastVideo venv has torch 2.12.0+cu126, the B200 runs torch 2.12.0+cu130 with cuDNN 9.20, and SandAI's container has
NVIDIA's torch 2.9 build. This round times that decode alone, in both environments, to check.

## Setup

One H100 is enough per run; the three runs can share a node, each on its own GPU, at the same time. **If you submit
through Slurm, name every job `test`** (`--job-name=test --output=test-%j.out`).

```bash
export WORK=...                                   # as before
export H=$WORK/FastVideo/handoff/magi2_h100 DUMPS=$WORK/dumps/r3c
git -C $WORK/FastVideo pull
mkdir -p $DUMPS
```

`decode_bench.py` loads only the decoder file from `$WORK/fv-1080p` (still at `b2137dbf7`) and the converted
`turbo_vae/` weights. It decodes a random 1080p latent (63 x 68 x 120, as the refiner's output) and prints the
versions, the decode time, peak memory, and the top CUDA kernels of one decoder call.

## Runs

**V1. FastVideo venv, default settings** (as the pipeline runs; about 10 minutes if the slowdown reproduces; limit
20 minutes):

```bash
CUDA_VISIBLE_DEVICES=0 python $H/decode_bench.py $WORK/fv-1080p $WORK/MAGI-2-preview-FastVideo-r3/turbo_vae default 1 \
    2>&1 | tee $DUMPS/V1_fv_default.log
```

**V2. FastVideo venv, cuDNN autotuning, two decodes** (the first decode tunes every shape and is slow even on B200;
the second shows the tuned speed; limit 40 minutes):

```bash
CUDA_VISIBLE_DEVICES=1 python $H/decode_bench.py $WORK/fv-1080p $WORK/MAGI-2-preview-FastVideo-r3/turbo_vae benchmark 2 \
    2>&1 | tee $DUMPS/V2_fv_benchmark.log
```

**V3. SandAI's container, default settings** (same script; it needs only torch and safetensors; limit 20 minutes):

```bash
CUDA_VISIBLE_DEVICES=2 python $H/decode_bench.py $WORK/fv-1080p $WORK/MAGI-2-preview-FastVideo-r3/turbo_vae default 1 \
    2>&1 | tee $DUMPS/V3_container_default.log
```

If the container has no `safetensors`, write that in the report and skip V3.

## Send back

No archive this time: paste into the report, for each of V1-V3, every `DECODE_BENCH` line and the kernel table that
follows the last one. They contain no paths or host names. Report any STOP right away: an error, or a run past its
limit (then send what it printed so far).
