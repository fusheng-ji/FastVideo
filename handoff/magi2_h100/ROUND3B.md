# MAGI-2 H100 parity: round 3b (1080p again, on the fixed PR 2)

Round 3 finished everything except the full 1080p comparison:

| Result | Value |
|---|---|
| Refiner on SandAI's exact inputs (`cmp_D3`) | starting latent exact; refined latent rel_l2 4.3e-3, cosine 0.999991 |
| Image-to-video, same inputs, vs FastVideo's own rerun | video 0.263 vs 0.250, audio 0.082 vs 0.181 |
| Text-encoder gap | the environment: each side reproduces its own embeddings exactly with SandAI's encoder code |

Why the 1080p runs stopped:

- **D3** ran out of GPU memory in the Turbo VAE decode. PR 2 moved the preview DiT back to the GPU right after the
  refiner, so its weights were still there while decoding.
- **D3h** hung, but not in FastVideo. Ranks 1-3 finished the video decode and moved on; rank 0 stayed in this folder's
  frame dump, which copied the whole 6.2 GB decoded clip to host memory before picking 8 frames. With the preview on
  the host the GPUs stayed at or below 69 GB through the decode.

Both are fixed:

- **PR 2**, commit `78c2f70f3` on `new-model/magi2-1080p`: after the refiner, the preview DiT stays in host memory
  through the video and audio decode, and a new `preview_reload_stage` moves it back to the GPU before the next
  request's denoising. `MAGI2_PREVIEW_HOST_DURING_DECODE` is no longer needed; leave it unset.
- **`fastvideo_dump.py`** now picks the 8 frames on the GPU, and prints `decoding starts` and
  `decoded ..., saved frames ... in X s` for each request, so the decode time is in the log.

## Setup

Same node type and allocation as round 3: one 4× H100 94 GB node. **If you submit through Slurm, name every job
`test`** (`--job-name=test --output=test-%j.out`).

```bash
export WORK=...                                   # as before
export H=$WORK/FastVideo/handoff/magi2_h100 DUMPS=$WORK/dumps/r3 C3=$WORK/dumps/r3/C3_official_1080p
git -C $WORK/FastVideo pull
git -C $WORK/FastVideo fetch origin new-model/magi2-1080p
git -C $WORK/fv-1080p checkout --detach 78c2f70f37bb184719429a5753212788385be0a7
git -C $WORK/fv-1080p log --oneline -1           # must print 78c2f70f3 [bugfix]: MAGI-2 refiner: keep the preview DiT ...
free -g > $DUMPS/r3b_host_mem_at_start.txt
```

No new download or conversion: `$WORK/MAGI-2-preview-FastVideo-r3` and round 3's C3 dump (`inputs.pt`,
`refiner_inputs.pt`, `outputs.pt`, `refiner_outputs.pt`) are reused. Check that C3's `.pt` files are still there.

Log GPU and host memory for both runs as in round 3 (`nvidia-smi ... -l 5` into `<run>_mem.csv`, `free -g -s 10`
into `<run>_host.txt`, each stopped by its own PID).

**Time limits.** Give D3b 60 minutes and E3 120 minutes. Round 3's D3h spent 28 of its 60 minutes loading.

**If a run stops printing** for 15 minutes after `decoding starts` (or anywhere else), it is stuck, not slow: SandAI's
whole decode took about a minute. Before killing it, record where each process is, if `py-spy` is available
(`pip install py-spy` in the FastVideo venv otherwise; it does not touch the run):

```bash
for pid in $(pgrep -f fastvideo_dump.py); do py-spy dump --pid $pid; done > $DUMPS/<run>_stacks.txt 2>&1
```

## Runs, in this order

FastVideo only; nothing on SandAI's side is re-run. `unset PYTORCH_CUDA_ALLOC_CONF` and `CUDA_VISIBLE_DEVICES=0,1,2,3`
as before.

**D3b. Refiner only, on C3's inputs, two requests.** As round 3's D3, on the fixed commit:

```bash
unset PYTORCH_CUDA_ALLOC_CONF
cd $WORK/fv-1080p
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD MAGI2_REFINE=1 MAGI2_REPEAT=2 \
MAGI2_OFFICIAL_INPUTS=$C3/inputs.pt MAGI2_INJECT_TEXT=1 \
MAGI2_OFFICIAL_REFINER=$C3/refiner_inputs.pt MAGI2_INJECT_PREVIEW=1 \
MAGI2_DUMP_DIR=$DUMPS/D3b_fv_refiner \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo-r3 4 2 $DUMPS/D3b_fv_refiner 2>&1 \
    | tee $DUMPS/D3b_fv_refiner.log
```

The log must show, per request:

- `refiner starts from the official preview latent`;
- `MAGI-2 refiner: refiner to host in X s; the preview DiT stays there until the next request`;
- `decoding starts`, then `decoded (1, 3, 249, 1088, 1920), saved frames ...`.

Request 1 must also show `MAGI-2 refiner: preview DiT back to GPU in X s` before its denoising.

**E3. Full 1080p on C3's noise and text, two requests,** exactly as in ROUND3.md, without
`MAGI2_PREVIEW_HOST_DURING_DECODE`:

```bash
cd $WORK/fv-1080p
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD MAGI2_REFINE=1 MAGI2_REPEAT=2 \
MAGI2_OFFICIAL_INPUTS=$C3/inputs.pt MAGI2_INJECT_TEXT=1 \
MAGI2_OFFICIAL_REFINER=$C3/refiner_inputs.pt \
MAGI2_DUMP_DIR=$DUMPS/E3_fv_1080p \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo-r3 4 100 $DUMPS/E3_fv_1080p 2>&1 \
    | tee $DUMPS/E3_fv_1080p.log
```

Then:

```bash
python $H/compare.py $C3 $DUMPS/D3b_fv_refiner/req0                     --json $DUMPS/cmp_D3b.json
python $H/compare.py $DUMPS/D3b_fv_refiner/req0 $DUMPS/D3b_fv_refiner/req1 --json $DUMPS/cmp_D3b_floor.json
python $H/compare.py $C3 $DUMPS/E3_fv_1080p/req0                        --json $DUMPS/cmp_E3.json
python $H/compare.py $DUMPS/E3_fv_1080p/req0 $DUMPS/E3_fv_1080p/req1    --json $DUMPS/cmp_E3_floor.json
```

As before, ignore `outputs.*` in `cmp_D3b` (2 preview steps against 100).

## What each comparison answers

| Comparison | Question | Hoped for |
|---|---|---|
| D3b finishing | Does the fixed PR 2 decode 1080p on 4× H100 94 GB? | Both requests finish; `nvidia-smi` stays below 94 GB |
| `cmp_D3b` refiner rows | Same as round 3's `cmp_D3` | Same numbers (4.3e-3) |
| `cmp_D3b_floor` | FastVideo's own run-to-run noise in the refiner and decode | Exact or far below `cmp_D3b` (the refiner is dense) |
| `cmp_D3b` `decoded_frames` | 1080p frames, given the same refined latent up to that 4.3e-3 | High PSNR; the Turbo VAE port is bit-exact on a fixed latent |
| `cmp_E3`, `cmp_E3_floor` | End to end at 1080p | `outputs.*` within the floor, as at 540p; refiner and frames within E3's floor |
| E3 log and `MAGI2_RESULT` | Speed and memory | Preview s/step, the swap lines, refiner s/step, decode time (from the two new lines), whole request; request 1 warm |

## Then stop and send back

- The four `compare.py` outputs and JSON files; both logs, `*_mem.csv`, `*_host.txt`, `r3b_host_mem_at_start.txt`,
  and any `*_stacks.txt`.
- `decoded_frames.npz` from all four request folders, the `MAGI2_RESULT` lines, and `E3_fv_1080p/magi2_req0.mp4`.
- No `.pt` files.

Pack them into `magi2_h100_r3b.tgz` (split into 90 MB parts if over 95 MB) and send it back the same way, on a new
branch `magi2-h100-results-r3b`. **Report any STOP right away.**

## Stop early if

- D3b runs out of GPU memory anywhere: send the log, the memory CSV and the OOM message, and skip E3.
- A run is stuck as described above: send `*_stacks.txt` and the log, and skip E3 if it was D3b.
- The host runs out of memory: send `*_host.txt` and the log.
- A shape mismatch, or an expected log line missing.
