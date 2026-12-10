# MAGI-2 H100: round 3d (does a newer cuDNN fix the Turbo VAE decode?)

Round 3c, attempt 2, passed and found the cause. The same 1080p decode (`(1, 3, 249, 1088, 1920)`):

| Run | Environment | Decode | Peak allocated / reserved |
|---|---|---|---|
| V1 | FastVideo venv: torch 2.12.0+cu126, cuDNN 9.10.2 | 629.8 s | 32.3 / 71.3 GiB |
| V2 | same, cuDNN autotuning, two decodes | 839.2 s, then 629.0 s | 32.3 / 47.8, 66.1 GiB |
| V3 | SandAI's container: torch 2.9 (NVIDIA 25.10), CUDA 13.0, cuDNN 9.24.0 | 13.0 s | 32.8 / 71.5 GiB |

Memory is the same; only the speed differs, by about 48x, and autotuning does not help. So cuDNN 9.10.2, the version
torch's cu126 wheel pins, has no fast kernel for these convolutions on H100, and the B200 runs (cuDNN 9.20, 16 s)
never saw it. This round runs the same decode in the **same venv** with newer cuDNN libraries preloaded. If one of
them brings the decode near 13 s, the fix is a cuDNN version note (and a runtime warning) in PR 2, not a code change.

The venv is not modified: each cuDNN goes into its own folder, and `LD_PRELOAD` loads it in place of the pinned one.
(`LD_LIBRARY_PATH` does not work here, because torch's libraries find cuDNN through a fixed RPATH; a preloaded
`libcudnn.so.9` is used instead, and it loads its engine libraries from its own folder. This was checked on our side:
`torch.backends.cudnn.version()` then reports the preloaded version, and every `libcudnn_*` library mapped in the
process comes from the overlay folder.)

## Setup

One H100 per run; the three runs can share a node, each on its own GPU, at the same time. **If you submit through
Slurm, name every job `test`** (`--job-name=test --output=test-%j.out`).

```bash
export WORK=...                                   # as before
export H=$WORK/FastVideo/handoff/magi2_h100 DUMPS=$WORK/dumps/r3d
git -C $WORK/FastVideo pull
mkdir -p $DUMPS
```

Install the three cuDNN versions into separate folders, with the FastVideo venv's Python (on a node with network
access; the folders must be on the shared file system). `--no-deps --target` leaves the venv itself unchanged:

```bash
for V in 9.20.0.48 9.24.0.43 9.29.0.40; do
    python -m pip install --no-deps --target $WORK/cudnn/$V nvidia-cudnn-cu12==$V
done
ls $WORK/cudnn/*/nvidia/cudnn/lib/libcudnn.so.9   # three files
```

`9.20.0.48` is the version the B200 runs use, `9.24.0.43` the one in SandAI's container, `9.29.0.40` the newest.

## Runs

The FastVideo venv, default settings, one decode each, limit 20 minutes each. `decode_bench.py` is unchanged from
round 3c.

**W1. cuDNN 9.20.0.48:**

```bash
CUDA_VISIBLE_DEVICES=0 LD_PRELOAD=$WORK/cudnn/9.20.0.48/nvidia/cudnn/lib/libcudnn.so.9 \
    python $H/decode_bench.py $WORK/fv-1080p $WORK/MAGI-2-preview-FastVideo-r3/turbo_vae default 1 \
    2>&1 | tee $DUMPS/W1_cudnn92000.log
```

**W2. cuDNN 9.24.0.43:**

```bash
CUDA_VISIBLE_DEVICES=1 LD_PRELOAD=$WORK/cudnn/9.24.0.43/nvidia/cudnn/lib/libcudnn.so.9 \
    python $H/decode_bench.py $WORK/fv-1080p $WORK/MAGI-2-preview-FastVideo-r3/turbo_vae default 1 \
    2>&1 | tee $DUMPS/W2_cudnn92400.log
```

**W3. cuDNN 9.29.0.40:**

```bash
CUDA_VISIBLE_DEVICES=2 LD_PRELOAD=$WORK/cudnn/9.29.0.40/nvidia/cudnn/lib/libcudnn.so.9 \
    python $H/decode_bench.py $WORK/fv-1080p $WORK/MAGI-2-preview-FastVideo-r3/turbo_vae default 1 \
    2>&1 | tee $DUMPS/W3_cudnn92900.log
```

**Check that the preload took:** in each run's `DECODE_BENCH env` line, `"cudnn"` must be `92000`, `92400` and
`92900` respectively. (`cudnn_wheels` still lists the venv's `9.10.2.21`; that is expected, since the venv is
unchanged.) If `"cudnn"` reads `91002`, the preload did not take: STOP and report the line.

## Send back

No archive: paste into the report, for each of W1-W3, every `DECODE_BENCH` line and the kernel table after the last
one. Please also paste the full round 3c report (`REPORT-r3c-attempt2.md`), including the V1 and V3 kernel tables;
the last message had only the summary. Report any STOP right away: an error (for example a cuDNN symbol or
`CUDNN_STATUS` error), the wrong `"cudnn"` version, or a run past its limit (then send what it printed so far).
