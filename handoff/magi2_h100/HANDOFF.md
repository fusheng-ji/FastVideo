# MAGI-2 Preview: H100 parity run

> **Rounds 1-3d are done ([ROUND2.md](ROUND2.md), [ROUND3.md](ROUND3.md), [ROUND3B.md](ROUND3B.md),
> [ROUND3C.md](ROUND3C.md), [ROUND3D.md](ROUND3D.md)). Round 3e's 540p runs are in [ROUND3E.md](ROUND3E.md); its 1080p
> run lost a worker, and the check and rerun are in [ROUND3E2.md](ROUND3E2.md).** On a 4× H100 94 GB node, both sides run 4-way;
> SandAI's code uses a copy of `configs/magi2_preview.json` with `cp_size` and `ep_size` set to 4. Don't set
> `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for FastVideo on nodes that block `pidfd_getfd`.

## Goal

Produce reference data from SandAI's own MAGI-2 code and compare FastVideo's port against it on the same hardware.

SandAI's code only runs on Hopper: it needs FlashAttention-3, MagiAttention and MagiCompiler. On B200 the port was
checked layer by layer against the official modules, with those three stubbed out. That covered a reduced full model,
real-weight layers 0 and 2, the text encoder and the audio decoder; all were bit-identical. The full 100-step pipeline
has only run on the FastVideo side so far.

These runs close that gap. Both pipelines run at 540p, seed 42, with the same prompt, and each dumps its denoiser's
inputs and outputs. Three questions are answered:

1. Do the prompt embeddings match? FastVideo encodes its own.
2. Given the same starting noise, do the final video and audio latents match after 2 steps and after 100?
3. Does the FastVideo port run on H100? That is the Hopper path: the Triton MoE kernel, not the grouped GEMMs used on
   B200.

### Noise differs by design

SandAI draws the starting noise from the CUDA RNG (`torch.cuda.manual_seed_all(42)`, then `randn` on the GPU).
FastVideo, like all its pipelines, draws it from a CPU generator. The same seed therefore gives different noise, and so
a different video.

`fastvideo_dump.py` can load the official run's noise (`MAGI2_OFFICIAL_INPUTS`) so that the two runs are directly
comparable. Prompt embeddings are not injected.

## What is in this folder

This folder lives on branch `magi2-h100-handoff` of `https://github.com/fusheng-ji/FastVideo`, which is the port
(`new-model/magi2`, based on upstream `da7e57344`) plus this folder. Below, `$H` is `$WORK/FastVideo/handoff/magi2_h100`.

| File | Purpose |
|---|---|
| `official_dump.py` | Runs SandAI's `inference/pipeline/entry.py` unchanged. Global rank 0 saves `inputs.pt` (noise, prompt and negative embeddings, timesteps) and `outputs.pt` (final latents, before VAE decoding) |
| `fastvideo_dump.py` | Runs FastVideo's `VideoGenerator` and saves the same two files with the same keys. Optionally injects the official noise |
| `compare.py` | Prints `exact`, `rel_l2`, `max_abs` and `cosine` per tensor; `--json` also writes them to a file |

## 0. Hardware

- **One node with 8× H100 80 GB**, and at least 512 GB of RAM. SandAI's code requires 8 Hopper GPUs.
- **FastVideo needs a GPU count that divides 12**: it splits each layer's 12 MoE heads across the GPUs. Use **6**
  of the 8.
  - At 6 GPUs, each holds about 53 GB of weights: 18 GB replicated plus 210/6 GB of experts.
  - 4 GPUs would need about 70 GB of weights per GPU plus activations, which exceeds 80 GB.
- **Disk:** about 290 GB for the release without the refiner, and about 3 GB more for the converted FastVideo repo.
  Conversion hard-links the large files; they are not copied.

## 1. Weights

```bash
export WORK=/path/on/h100/magi2          # any directory with room
hf download sand-ai/MAGI-2-preview --revision 2dea51b64db47ee5b4402d36fd90829a0c58913b \
    --exclude "refiner/*" --local-dir $WORK/MAGI-2-preview
```

540p does not use the refiner. SandAI's code decodes with `turbo_vae/` and `vae/`; FastVideo reads `preview/`,
`text_encoder/` and `stable-audio-open-1.0/`.

## 2. SandAI environment

Use their Docker image at the pinned commit `073c84f2102ec3c9287623113a103c14402770ad`. Their README says each commit
has a tag `sandai/magi-2-preview:<commit>`, and `/etc/magi2-build-info` in the image records what it was built from.
Mount `$WORK` into the container (it holds the weights, both checkouts and this folder).

```bash
git clone https://github.com/SandAI-org/MAGI-2-preview $WORK/magi2-official
git -C $WORK/magi2-official checkout 073c84f2102ec3c9287623113a103c14402770ad
export MAGI2_CKPT_ROOT=$WORK/MAGI-2-preview
```

## 3. FastVideo environment

```bash
git clone -b magi2-h100-handoff https://github.com/fusheng-ji/FastVideo $WORK/FastVideo
cd $WORK/FastVideo
UV_TORCH_BACKEND=cu126 uv pip install -e .         # or cu128/cu130 to match the driver
python scripts/checkpoint_conversion/convert_magi2_to_fastvideo.py \
    --src $WORK/MAGI-2-preview --dst $WORK/MAGI-2-preview-FastVideo
```

The converter downloads the Diffusers Wan2.2 VAE (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `vae/` only, about 3 GB). It
uses `--link symlink` automatically if the destination is on another filesystem.

## 4. Runs

Run them in this order: each FastVideo run reads the noise of the official run before it. Use absolute dump paths.

```bash
export DUMPS=$WORK/dumps H=$WORK/FastVideo/handoff/magi2_h100
```

**A. Official, 2 steps.** In the SandAI container, from `$WORK/magi2-official`:

```bash
cd $WORK/magi2-official
PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_ALGO="^NVLS" \
MAGI2_DUMP_DIR=$DUMPS/official_s2 torchrun --nproc_per_node=8 $H/official_dump.py \
    --resolution 540p --prompt-file assets/sample_enhanced_t2v.json --seed 42 \
    --num-inference-steps 2 --output $DUMPS/official_s2 2>&1 | tee $DUMPS/official_s2.log
```

**B. FastVideo, 2 steps, official noise.** In the FastVideo environment, from `$WORK/FastVideo`. The default prompt
file `assets/prompts/magi2_preview_t2v.json` is a byte-for-byte copy of SandAI's `assets/sample_enhanced_t2v.json`.

```bash
cd $WORK/FastVideo
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
MAGI2_DUMP_DIR=$DUMPS/fastvideo_s2 MAGI2_OFFICIAL_INPUTS=$DUMPS/official_s2/inputs.pt \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo 6 2 $DUMPS/fastvideo_s2 2>&1 | tee $DUMPS/fastvideo_s2.log
python $H/compare.py $DUMPS/official_s2 $DUMPS/fastvideo_s2 --json $DUMPS/compare_s2.json
```

Check the 2-step comparison before going on; it takes minutes, the 100-step runs take much longer. If it is badly off,
stop and send the results back.

**C. Official, 100 steps:** as in A, with `--num-inference-steps 100` and `official_s100` in place of `official_s2`.

**D. FastVideo, 100 steps, official noise:** as in B, with `100` steps and `s100` in place of `s2`, then:

```bash
python $H/compare.py $DUMPS/official_s100 $DUMPS/fastvideo_s100 --json $DUMPS/compare_s100.json
```

**E. Optional: FastVideo, 100 steps, its own noise.** As in D, without `MAGI2_OFFICIAL_INPUTS`. This is the H100
counterpart of the B200 run below.

Each FastVideo run prints a `MAGI2_RESULT` line with load time, generation time and peak memory, and the progress bar
shows seconds per step. SandAI's code logs memory around denoising and decoding.

## 5. What to expect

| Comparison | Expected |
|---|---|
| `inputs.video_noise` and `inputs.audio_noise` | `exact=True`, because they are injected. Otherwise the injection failed |
| `inputs.text` and `inputs.negative_text` | Exact or close to it: the encoder was bit-identical on B200, and the shapes must match. A different token length points to a different prompt or tokenizer setup |
| `outputs.*` after 2 steps | Close, within bf16 noise: `rel_l2` around 1e-2 or below and `cosine` > 0.999. The two use different GPU layouts (8 vs 6) and different attention kernels (FA3 vs cuDNN SDPA), so they are not bit-identical |
| `outputs.*` after 100 steps | Further apart, because MoE top-k routing amplifies small differences. Compare the two videos by eye: same scene, layout and audio timing |

Reference result from B200, with FastVideo's own noise: job 1319812, 2× B200 (outputs in `magi2-runs/out/1319812/` on the B200 machine, not in this branch).

- **Output:** 10.2 s per step, 152 GB peak per GPU. The video shows the barista scene, and the audio has a speech
  burst at 5.6–7.2 s, matching the prompt's dialogue at 00:05.6–00:07.4.

## 6. What to send back

- **Dumps:** `$DUMPS/compare_s2.json` and `compare_s100.json`, the `compare.py` output, and the four `.log` files. The
  `inputs.pt` and `outputs.pt` files are about 11 MB each; copy them too.
- **Videos:** SandAI's are `$DUMPS/official_*/sample_000.mp4`; FastVideo's are `$DUMPS/fastvideo_*/magi2_preview_t2v.mp4`.
- **Timing and memory:** FastVideo seconds per step on 6× H100, its peak memory, and SandAI's on 8× H100.
- **Versions:** the SandAI image tag used, and the torch and CUDA versions in the FastVideo environment.

## Troubleshooting

- **`num_gpus must divide 12` or a head-count error in FastVideo:** use 6 GPUs, or 12 on two nodes. 8 does not
  work.
- **FastVideo out of memory on 6 GPUs:** the Triton MoE path keeps its intermediates fused, so this is not expected.
  If it happens, send the log; do not fall back to 4 GPUs.
- **`[fastvideo_dump] injected official noise` missing from the log:** `MAGI2_OFFICIAL_INPUTS` was not set or not
  visible to the run.
- **Shape mismatch on the noise:** the resolution or duration differs between the two runs. Both must be 512×896 and
  10 s.
