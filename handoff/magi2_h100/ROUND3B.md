# MAGI-2 H100 parity: round 3b (1080p again, on the fixed PR 2), attempt 3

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

**Attempt 1 (2026-12-09, lrz m4) was stopped while loading, wrongly.** Its stall rule (15 minutes without output)
fired during the preview DiT's weight load, which was still progressing: GPU memory rose steadily to 42 GB per GPU.
FastVideo reads its slices of the shards at only about 150 MB/s in total when they are not in the page cache. Round
3's D3h loaded at the same rate on 8q and took 23.5 minutes. D3 and the image-to-video runs loaded in about 6 minutes,
because SandAI's run had just read the same files. A sequential read of the shards runs at about 1 GB/s (`dd`), so
the setup below now reads them once into the page cache before each run, and the stall rule only counts time when
GPU memory is not growing either.

**Attempt 2 (2026-12-09, lrz m4): request 0 passed, request 1 ran out of memory.** Request 0 matched round 3
(`cmp_D3b`: refined latent rel_l2 4.287e-3, cosine 0.999991; decoded frames 55.81 dB PSNR, worst frame 54.15 dB) and
decoded 1080p in 72.4 s at a 77,080 MiB PyTorch peak. Request 1 ran out of memory as its denoising started: the worker
held 84.85 GiB of GPU 0 and the main process another 7.87 GiB. That second number was the cause. The main process
converted request 0's decoded clip (a CUDA tensor shared by the worker) to uint8 on GPU 0 itself, and its own
allocator kept that memory. Reproduced on a small model: 7,444 MiB stayed reserved in the main process after each
1080p request. Fixed in **PR 2, commit `b2137dbf7`**: the decode stage converts to uint8 in the worker and hands the
main process host memory, as FastVideo's MiniMax-H3 decode already does. The main process now keeps 0 MiB after each
request and the saved videos are byte-identical. The preview reload also empties the CUDA cache first. The warm-up
changed nothing on lrz (the files were already in the page cache), yet loading took 1014 s, so allow for that.

## Setup

Same node type and allocation as round 3: one 4× H100 94 GB node. **If you submit through Slurm, name every job
`test`** (`--job-name=test --output=test-%j.out`).

```bash
export WORK=...                                   # as before
export H=$WORK/FastVideo/handoff/magi2_h100 DUMPS=$WORK/dumps/r3 C3=$WORK/dumps/r3/C3_official_1080p
git -C $WORK/FastVideo pull
git -C $WORK/FastVideo fetch origin new-model/magi2-1080p
git -C $WORK/fv-1080p checkout --detach b2137dbf72aed97d0a1d8fd9c46745d7b572da79
git -C $WORK/fv-1080p log --oneline -2           # must print b2137dbf7 [bugfix]: MAGI-2: hand the main process host uint8
                                                 # frames ..., then 78c2f70f3 [bugfix]: MAGI-2 refiner: keep the preview ...
mkdir -p $DUMPS/not-green-r3b-attempt2           # attempt 2's D3b files and cmp_D3b*, moved as they are
free -g > $DUMPS/r3b_host_mem_at_start.txt
```

No new download or conversion: `$WORK/MAGI-2-preview-FastVideo-r3` and round 3's C3 dump (`inputs.pt`,
`refiner_inputs.pt`, `outputs.pt`, `refiner_outputs.pt`) are reused. Check that C3's `.pt` files are still there.

Log GPU and host memory for both runs as in round 3 (`nvidia-smi ... -l 5` into `<run>_mem.csv`, `free -g -s 10`
into `<run>_host.txt`, each stopped by its own PID).

**Warm the page cache right before each FastVideo run** (about 4 minutes at 1 GB/s for 242 GB; the node needs that
much free RAM, which 8q had). Use the same two directories, then check that `buff/cache` in `free -g` grew by about
240 GB:

```bash
ls $WORK/MAGI-2-preview-FastVideo-r3/transformer/*.safetensors $WORK/MAGI-2-preview-FastVideo-r3/transformer_2/*.safetensors \
    | xargs -P 8 -I{} cat {} > /dev/null
free -g
```

If the node has less free RAM than that, skip the warm-up and allow 30 more minutes for loading. If `buff/cache` already
holds the files (as on lrz in attempt 2), the warm-up only takes a minute or two; run it anyway.

**Per-process GPU memory.** Besides `<run>_mem.csv`, log each process's GPU memory, so the main process can be told
apart from the workers (stop it by its PID like the others):

```bash
nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,used_memory --format=csv -l 15 > $DUMPS/<run>_procs.csv &
```

The main process (the `python $H/fastvideo_dump.py` you started, not its workers) should stay at its CUDA context,
well under 1 GiB, for the whole run.

**Time limits.** Give D3b 60 minutes and E3 120 minutes.

**When is a run stuck?**
- **During loading** (before the first `Running pipeline stages` line), it is stuck only if, for 15 minutes, there is
  no new log line **and** GPU memory in `<run>_mem.csv` has not grown. A slow load keeps raising GPU memory.
- **After `Running pipeline stages`**, 15 minutes without any new log output (progress-bar updates count) means
  stuck: SandAI's whole 1080p decode took about a minute, and every stage prints something.

**Stacks.** `py-spy` cannot attach on nodes with `ptrace_scope=2` (lrz). `fastvideo_dump.py` now writes its own:
every 10 minutes (`MAGI2_STACK_EVERY`, in seconds), the main process and each worker append the Python stacks of all
their threads to `$MAGI2_DUMP_DIR/stacks_<pid>.txt`. Nothing needs attaching; send those files with the results.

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

Request 1 must also show `MAGI-2 refiner: preview DiT back to GPU in X s` before its denoising, and run to its own
`MAGI2_RESULT` line.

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

- The four `compare.py` outputs and JSON files; both logs, `*_mem.csv`, `*_procs.csv`, `*_host.txt`,
  `r3b_host_mem_at_start.txt`,
  the `free -g` output after each warm-up, and every `stacks_<pid>.txt` (inside the dump folders).
- `decoded_frames.npz` from all four request folders, the `MAGI2_RESULT` lines, and `E3_fv_1080p/magi2_req0.mp4`.
- No `.pt` files.

Pack them into `magi2_h100_r3b.tgz` (split into 90 MB parts if over 95 MB) and send it back the same way, on a new
branch `magi2-h100-results-r3b`. **Report any STOP right away.**

## Stop early if

- D3b runs out of GPU memory anywhere: send the log, both memory CSVs and the full OOM message (every line of it,
  including PyTorch's allocated and reserved split), and skip E3.
- A run is stuck as described above: send its `stacks_<pid>.txt` files and the log, and skip E3 if it was D3b.
- The host runs out of memory: send `*_host.txt` and the log.
- A shape mismatch, or an expected log line missing.
