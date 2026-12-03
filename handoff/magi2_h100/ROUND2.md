# MAGI-2 H100 parity: round 2

Round 1 (one 4× H100 94 GB node, both sides 4-way, 2 steps) gave:

| Tensor | exact | rel_l2 | cosine |
|---|---|---|---|
| video_noise, audio_noise | True | 0 | 1.0 |
| text | False | 5.4e-2 | 0.9985 |
| negative_text | False | 1.5e-2 | 0.9999 |
| outputs.video | False | 5.5e-2 | 0.9985 |
| outputs.audio | False | 8.0e-2 | 0.9968 |

FastVideo then failed returning its result with `pidfd_getfd: Operation not permitted`, so it wrote no video.

## What round 1 showed

1. **The text gap comes from where each side runs the encoder.** SandAI's engine runs the 27B Qwen3.5 encoder **on
   the CPU** by default: `MAGI2_TEXT_ENC_OFFLOAD_MODE` is unset, so the mode is `cpu`, in
   `inference/pipeline/inference_engine.py`. FastVideo runs it on the GPU. bf16 CPU and GPU matmuls round
   differently, and the difference grows over 60 layers. The official `roundtrip` mode runs the same encoder on the
   GPU, which is what FastVideo does. Embeddings that differ by 5% are enough to explain outputs that differ by 5%, so
   round 1 does not yet say anything about the DiT itself.
2. **`pidfd_getfd` comes from `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.** With expandable segments, PyTorch
   shares CUDA tensors between processes through `pidfd_getfd`, and that node does not allow it. FastVideo's worker
   hands its result to the main process this way. Without expandable segments PyTorch uses ordinary CUDA IPC. The
   setting was only needed on B200 (grouped-GEMM path); Hopper uses the fused Triton MoE kernel. **Leave it unset for
   FastVideo.**

## Setup

On the H100 machine, update the FastVideo checkout. This adds `MAGI2_INJECT_TEXT` to `fastvideo_dump.py` and adds
this file. The port itself is unchanged.

```bash
git -C $WORK/FastVideo pull
export H=$WORK/FastVideo/handoff/magi2_h100 DUMPS=$WORK/dumps
```

Do all four runs in **one allocation** on one 4× H100 node, in this order. Log GPU memory for each run with
`nvidia-smi --query-gpu=index,memory.used --format=csv -l 10 > $DUMPS/<run>_mem.csv &`, and stop the logger
afterwards by its own PID.

**A2. SandAI, 2 steps, encoder on the GPU.** In the container, from `$WORK/magi2-official`:

```bash
PYTHONPATH=$PWD MAGI2_CKPT_ROOT=$WORK/MAGI-2-preview PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_ALGO="^NVLS" \
MAGI2_TEXT_ENC_OFFLOAD_MODE=roundtrip MAGI2_DUMP_DIR=$DUMPS/official_s2_gputext \
torchrun --nproc_per_node=4 $H/official_dump.py \
    --resolution 540p --config $WORK/magi2_preview_4gpu.json --prompt-file assets/sample_enhanced_t2v.json \
    --seed 42 --num-inference-steps 2 --output $DUMPS/official_s2_gputext 2>&1 | tee $DUMPS/official_s2_gputext.log
```

The log's offload line must show `text_enc=roundtrip`. Expandable segments are fine here, because SandAI's code does
not pass CUDA tensors between processes; round 1 ran this way.

**B2. FastVideo, 2 steps, A2's noise, its own text.** In the FastVideo venv, from `$WORK/FastVideo`. There is no
`PYTORCH_CUDA_ALLOC_CONF`; make sure it is not set in the shell or the job environment.

```bash
unset PYTORCH_CUDA_ALLOC_CONF
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD \
MAGI2_DUMP_DIR=$DUMPS/fastvideo_s2_owntext MAGI2_OFFICIAL_INPUTS=$DUMPS/official_s2_gputext/inputs.pt \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo 4 2 $DUMPS/fastvideo_s2_owntext 2>&1 \
    | tee $DUMPS/fastvideo_s2_owntext.log
```

**B3. FastVideo, 2 steps, A2's noise and A2's text.** As B2, with `MAGI2_INJECT_TEXT=1` added and `s2_injtext` in
place of `s2_owntext`. The log must show `[fastvideo_dump] injected official prompt embeddings`.

**B3b. B3 again, unchanged,** into `fastvideo_s2_injtext_rerun`. This measures FastVideo's own run-to-run noise, since
its MoE scatter uses bf16 atomics.

Then compare:

```bash
python $H/compare.py $DUMPS/official_s2_gputext $DUMPS/fastvideo_s2_owntext      --json $DUMPS/cmp_owntext.json
python $H/compare.py $DUMPS/official_s2_gputext $DUMPS/fastvideo_s2_injtext      --json $DUMPS/cmp_injtext.json
python $H/compare.py $DUMPS/fastvideo_s2_injtext $DUMPS/fastvideo_s2_injtext_rerun --json $DUMPS/cmp_fv_rerun.json
python $H/compare.py $DUMPS/official_s2 $DUMPS/official_s2_gputext               --json $DUMPS/cmp_official_cpu_vs_gpu.json
```

The last line compares round 1's official run (CPU text) with A2 (GPU text). Its `text` row shows directly how much
the encoder device alone changes the embeddings; noise and timesteps should be exact.

## What each comparison answers

| Comparison | Question | Hoped for |
|---|---|---|
| `cmp_official_cpu_vs_gpu` text rows | Is the round-1 text gap just CPU vs GPU? | Around 5e-2, like round 1 |
| `cmp_owntext` text rows | Does FastVideo's encoder match SandAI's on the GPU? | Exact or rel_l2 ≲ 1e-2 |
| `cmp_injtext` outputs | Do the DiT and sampler match, given identical inputs? | rel_l2 ≲ 1e-2, cosine > 0.9999 |
| `cmp_fv_rerun` outputs | How large is FastVideo's own run-to-run noise? | ≲ 1e-2; it puts `cmp_injtext` in context |
| B2 and B3 finish | Is the pidfd problem gone? | `MAGI2_RESULT` printed and an mp4 written |

## Then stop and send back

- All five `compare.py` outputs and the JSON files.
- The logs and `*_mem.csv` files of A2, B2, B3 and B3b.
- The four new dump folders: `inputs.pt`, `outputs.pt`, and any videos.
- FastVideo's peak memory without expandable segments, and its seconds per step.

Don't run the 100-step runs C/D yet. Whether they use GPU text, and what to look for, depends on these results.

## Stop early if

- B2 or B3 runs out of memory without expandable segments: send the log and the memory CSV.
- A2 runs out of memory with `text_enc=roundtrip`: the 27B encoder takes about 54 GB on each GPU while it runs.
  Send the log.
- Any shape mismatch, or an injection line missing from a log.
