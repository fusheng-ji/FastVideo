# MAGI-2 H100: round 3e (whole requests with a fast cuDNN; 540p memory)

Round 3d settled the decode: in the same venv, preloading cuDNN 9.20, 9.24 or 9.29 takes the 1080p Turbo VAE decode
from 630 s (the cu126 wheel's cuDNN 9.10.2) to 13 s, as in SandAI's container. PR 2 now documents that and warns
about it. Why 9.10 is slow does not matter for the fix, so this round does not profile it. It measures what the PRs
still lack:

- **Node A, E3e:** a whole 1080p request on H100 with a fast cuDNN. Round 3b's 24.1 and 20.9 min still included
  the 9.5-minute decode. It also gives a third end-to-end sample against SandAI's C3.
- **Node B, F3 and F3n:** the default 540p request (the Wan2.2 VAE, no refiner), two requests each, once with the
  venv's cuDNN 9.10 and once with 9.20. #2139 has no `nvidia-smi` peak for H100 at 540p yet, and the Wan2.2 VAE
  decode also runs 3D convolutions, so the pair shows whether cuDNN 9.10 slows 540p too.

The two nodes run at the same time. Allow about 1 hour for node A and 2 hours for node B, loading included.

## Setup (both nodes)

One 4x H100 94 GB node each. **Name every Slurm job `test`** (`--job-name=test --output=test-%j.out`).

```bash
export WORK=...                                   # as before
export H=$WORK/FastVideo/handoff/magi2_h100 DUMPS=$WORK/dumps/r3e C3=$WORK/dumps/r3/C3_official_1080p
export CUDNN920=$WORK/cudnn/9.20.0.48/nvidia/cudnn/lib/libcudnn.so.9     # installed in round 3d
git -C $WORK/FastVideo pull
git -C $WORK/fv-1080p log --oneline -1           # still b2137dbf7 [bugfix]: MAGI-2: hand the main process host uint8 ...
mkdir -p $DUMPS
LD_PRELOAD=$CUDNN920 python -c "import torch; print(torch.backends.cudnn.version())"   # must print 92000
```

`fastvideo_dump.py` now times the decode itself: each request's line reads
`decoded (...) in X s (cuDNN N), saved frames ... in Y s`. `X` is the decode; `N` is the cuDNN the worker actually
loaded.

As in round 3b, for every run:

- `unset PYTORCH_CUDA_ALLOC_CONF`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, run from `$WORK/fv-1080p` with `PYTHONPATH=$PWD`.
- Warm the page cache right before the run, then record `free -g`:

  ```bash
  ls $WORK/MAGI-2-preview-FastVideo-r3/transformer/*.safetensors $WORK/MAGI-2-preview-FastVideo-r3/transformer_2/*.safetensors \
      | xargs -P 8 -I{} cat {} > /dev/null
  free -g > $DUMPS/<run>_warm_free.txt
  ```

- Log memory, each logger stopped by its own PID:
  - `nvidia-smi ... -l 5` into `<run>_mem.csv`;
  - `nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,used_memory --format=csv -l 15` into `<run>_procs.csv`;
  - `free -g -s 10` into `<run>_host.txt`.
- Apply round 3b's stall rule:
  - **while loading:** stuck only if there is no new log line and GPU memory doesn't grow for 15 minutes;
  - **after `Running pipeline stages`:** stuck after 15 minutes with no output at all.

## Node A: E3e, full 1080p with cuDNN 9.20, two requests (limit 120 minutes)

Round 3b's E3, unchanged except for the preload and the dump folder:

```bash
cd $WORK/fv-1080p
LD_PRELOAD=$CUDNN920 CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD MAGI2_REFINE=1 MAGI2_REPEAT=2 \
MAGI2_OFFICIAL_INPUTS=$C3/inputs.pt MAGI2_INJECT_TEXT=1 \
MAGI2_OFFICIAL_REFINER=$C3/refiner_inputs.pt \
MAGI2_DUMP_DIR=$DUMPS/E3e_fv_1080p \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo-r3 4 100 $DUMPS/E3e_fv_1080p 2>&1 \
    | tee $DUMPS/E3e_fv_1080p.log
```

Both requests' decode lines must show `(cuDNN 92000)`. If they show `91002`, the preload did not reach the workers:
STOP and report.

Then compare against C3, against the rerun, and against round 3b's E3:

```bash
python $H/compare.py $C3 $DUMPS/E3e_fv_1080p/req0                              --json $DUMPS/cmp_E3e.json
python $H/compare.py $DUMPS/E3e_fv_1080p/req0 $DUMPS/E3e_fv_1080p/req1         --json $DUMPS/cmp_E3e_floor.json
python $H/compare.py $WORK/dumps/r3/E3_fv_1080p/req0 $DUMPS/E3e_fv_1080p/req0  --json $DUMPS/cmp_E3e_vs_E3.json
```

If round 3b's `E3_fv_1080p/req0` no longer holds its `.pt` files, skip the last compare and say so.

## Node B: F3 then F3n, default 540p, two requests each (limit 90 minutes each)

FastVideo's own prompt and noise (no injection), 100 steps, no refiner. Run F3 with the venv as it is, then F3n with
the preload, one after the other on the same node:

```bash
cd $WORK/fv-1080p
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD MAGI2_REPEAT=2 MAGI2_DUMP_DIR=$DUMPS/F3_fv_540p \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo-r3 4 100 $DUMPS/F3_fv_540p 2>&1 \
    | tee $DUMPS/F3_fv_540p.log

LD_PRELOAD=$CUDNN920 CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD MAGI2_REPEAT=2 MAGI2_DUMP_DIR=$DUMPS/F3n_fv_540p \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo-r3 4 100 $DUMPS/F3n_fv_540p 2>&1 \
    | tee $DUMPS/F3n_fv_540p.log
```

F3's decode lines must show `(cuDNN 91002)` and F3n's `(cuDNN 92000)`, at 512x896. No compares are needed: the two runs use the same seed, so the decode time is the only
difference that matters.

## Send back

**Paste into the report**, per run:

- every `MAGI2_RESULT` line;
- every `decoded ... in X s (cuDNN N)` line;
- every `MAGI-2 refiner: ...` swap line (E3e only);
- the final progress-bar line of each denoising loop, with its s/it;
- the load time;
- from `<run>_mem.csv`, the peak `memory.used` per GPU;
- from `<run>_procs.csv`, the main process's peak;
- for E3e, the three compare outputs (the `.txt` text).

**Then commit** the logs, the CSVs, `*_host.txt`, `*_warm_free.txt`, the compare `.txt`/`.json` files, and each
request folder's `decoded_frames.npz`:

- commit to a new branch `magi2-h100-results-r3e`;
- include no `.pt` or `.mp4` files;
- if it is over 95 MB, split it into 90 MB parts.

**Push only after Wenbo's OK.**

Report any STOP right away:

- an out-of-memory error: send the full message, including PyTorch's allocated and reserved split;
- the wrong cuDNN number in a decode line;
- a run stuck by the rule above: send its `stacks_<pid>.txt` files and the log;
- a run past its limit.

On a STOP on one node, the other node's runs continue.
