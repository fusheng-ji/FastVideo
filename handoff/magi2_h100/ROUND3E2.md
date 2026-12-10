# MAGI-2 H100: round 3e2 (why E3e lost a worker; then E3e again)

E3e stopped: about 1 s after `Running pipeline stages`, one worker process was gone, with no Python traceback.

**GPU memory was not the cause.** E3e's GPUs held 84-88 GB at that moment. Round 3b's E3, the same run without the
preload, held the same 80-88 GB at the same point and then 93 GB through denoising, without trouble.

**The only change from round 3b is the preloaded cuDNN 9.20.** The request's first stage is prompt encoding, and the
Qwen3.5-27B encoder runs on the GPU there. Its Gated DeltaNet layers call a depthwise `Conv1d`, and its attention
layers call SDPA. Both can go to cuDNN, and nothing before that point does. The decode benchmark in round 3d only
exercised `Conv3d`.

A death without a traceback suggests a fatal signal (for example a segfault inside cuDNN). `fastvideo_dump.py` only
wrote periodic stacks, not one on a fatal signal; it now does both.

This round first checks each cuDNN op the pipeline uses, on one GPU, with each cuDNN version (a few minutes). Then it
reruns E3e with a version that passes, and the new crash stacks in place.

## Setup

As in ROUND3E.md (same `$WORK`, `$H`, `$C3`, `fv-1080p` still at `b2137dbf7`). Name every Slurm job `test`.

```bash
export DUMPS=$WORK/dumps/r3e2
git -C $WORK/FastVideo pull
mkdir -p $DUMPS
```

## Step 1: one-GPU op check (about 5 minutes, limit 20)

Each op runs in its own process, so a crash names the op. Run this in the FastVideo venv, from any directory:

```bash
for V in none 9.20.0.48 9.24.0.43 9.29.0.40; do
  for T in conv1d sdpa sdpa_cudnn sdpa_dit conv3d; do
    if [ $V = none ]; then PRE=; else PRE=$WORK/cudnn/$V/nvidia/cudnn/lib/libcudnn.so.9; fi
    CUDA_VISIBLE_DEVICES=0 LD_PRELOAD=$PRE timeout 300 python $H/cudnn_check.py $T > $DUMPS/check_${V}_${T}.log 2>&1
    echo "$V $T exit=$?" | tee -a $DUMPS/check_summary.txt
  done
done
```

Paste `check_summary.txt` into the report.

For every line with a nonzero exit, also paste the last 30 lines of its log. That covers the faulthandler stack, an
error message, or `timeout`'s 124.

A line `CUDNN_CHECK sdpa forced cuDNN: no kernel ...` is not a failure.

## Step 2: E3e2 (limit 120 minutes)

Pick the cuDNN for E3e2 from Step 1:

- **Some versions pass every check:** use the lowest such version among 9.20.0.48, 9.24.0.43 and 9.29.0.40.
- **Every preloaded version fails a check, and `none` passes:** STOP after Step 1 and report. The preload itself is
  then the problem, and E3e2 would only fail again.
- **Every check passes for every version** (the crash does not reproduce on one GPU): use 9.20.0.48 again, so that
  the new crash stacks show where E3e died.

Then run E3e exactly as in ROUND3E.md, with that version's `libcudnn.so.9` as `LD_PRELOAD` and `E3e2_fv_1080p` in
place of `E3e_fv_1080p` (dump folder, log name, compares). Use the same memory logs, warm-up and stall rule as in
ROUND3E.md. Both decode lines must show the chosen version (for example `(cuDNN 92400)`).

If a worker dies again, the log now holds its stack (`Fatal Python error: ...` and the thread stacks, prefixed by the
worker's pid). Paste that part of the log, the last 50 lines before it, and the `nvidia-smi` lines from the last 30
seconds before it. Also check whether the node's kernel log (`dmesg`, if readable) or Slurm (`sacct -j <job>
--format=JobID,State,ExitCode,MaxRSS`) records an OOM kill or a signal. Then STOP.

F3n on the other node also preloads cuDNN 9.20 and runs the same prompt encoding. If F3n has already run, report how
it ended; that is a second test of the same question.

## Send back

- **Step 1:** `check_summary.txt`, and the failing logs as above.
- **If E3e2 finished**, everything ROUND3E.md's "Send back" lists for E3e: the `MAGI2_RESULT` lines, the decode and
  swap lines, the s/it lines, the load time, the GPU and main-process peaks, and the three compares.
- **Commit** to `magi2-h100-results-r3e` together with round 3e's files, and push only on Wenbo's OK.
- **Report any STOP right away.**
