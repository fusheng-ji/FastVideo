# MAGI-2 H100 parity: round 3 (1080p refiner and image-to-video)

Rounds 1 and 2 settled the 540p text-to-video port (PR 1, hao-ai-lab/FastVideo#2139). With SandAI's noise and prompt
embeddings injected, FastVideo's 100-step output is as far from SandAI's as FastVideo is from its own rerun:

| Relative L2 (video / audio) | 2 steps | 100 steps |
|---|---|---|
| FastVideo vs SandAI, same inputs | 3.94e-2 / 4.59e-2 | 0.435 / 0.180 |
| FastVideo vs FastVideo rerun | 3.94e-2 / 4.90e-2 | 0.443 / 0.318 |

Round 3 does the same for the two later PRs, on the same node and the same way:

- **1080p** (PR 2, `new-model/magi2-1080p`): the 6.7B refiner DiT and the Turbo VAE run after the 540p preview.
- **Image-to-video** (PR 3, `new-model/magi2-i2v`): 540p, conditioned on a first frame.

It also answers whether PR 2's 1080p path fits on 4× H100 94 GB, and finishes round 2's text-encoder check.

## What changed in this folder

| File | Change |
|---|---|
| `official_dump.py` | Also saves, at 1080p, `refiner_inputs.pt` (the preview latent going in, the re-noising `noise`, the upsampled and re-noised `start_latent`) and `refiner_outputs.pt`. For image-to-video, `inputs.pt` gains `image_latent` and `image_special_tokens`. Every run saves `decoded_frames.npz`: eight evenly spaced decoded frames, uint8, before video encoding |
| `fastvideo_dump.py` | The same files with the same keys. New switches: `MAGI2_REFINE`, `MAGI2_OFFICIAL_REFINER`, `MAGI2_INJECT_PREVIEW`, `MAGI2_IMAGE`, `MAGI2_PROMPT_FILE`, `MAGI2_REPEAT`, `MAGI2_PREVIEW_HOST_DURING_DECODE` (documented at the top of the file). `MAGI2_INJECT_TEXT=1` now also injects the reference image's latent and special token |
| `compare.py` | Also compares `refiner_*.pt` when both sides have them, and `decoded_frames.npz` (PSNR) |

`MAGI2_REPEAT=2` runs two requests in one process, dumping into `req0/` and `req1/`. The second request is FastVideo's
run-to-run floor and the warm timing, without a second model load.

All of this was checked locally on random-weight tiny models: two requests give identical dumps, every injection
reaches the model, and the refiner's starting latent matches the release's formula exactly with the injected noise.

## Setup

One allocation on one 4× H100 94 GB node, as in round 2. **If you submit through Slurm, name every job `test`**
(`--job-name=test --output=test-%j.out`).

```bash
export WORK=...                                   # as in rounds 1 and 2
export H=$WORK/FastVideo/handoff/magi2_h100 DUMPS=$WORK/dumps/r3
mkdir -p $DUMPS
free -g > $DUMPS/host_mem_at_start.txt
```

**1. This folder.** Pull it into the round-1 checkout:

```bash
git -C $WORK/FastVideo pull
```

**2. The PR 2 and PR 3 code, as worktrees of the same checkout.** Use exactly these commits:

```bash
git -C $WORK/FastVideo fetch origin new-model/magi2-1080p new-model/magi2-i2v
git -C $WORK/FastVideo worktree add --detach $WORK/fv-1080p 530d255be143cc1cdfe1029348723ff6165ba751
git -C $WORK/FastVideo worktree add --detach $WORK/fv-i2v   7535cae89bc82f1754238662fb1f043e7c251fa3
```

No reinstall is needed: each FastVideo run below puts its worktree first on `PYTHONPATH`. Check once that it is
picked up; both lines must print a path under the worktree:

```bash
cd $WORK/fv-1080p && PYTHONPATH=$PWD python -c "import fastvideo.pipelines.basic.magi2.refiner as m; print(m.__file__)"
cd $WORK/fv-i2v && PYTHONPATH=$PWD python -c "import fastvideo.pipelines.basic.magi2.stages as m; print(m.__file__)"
```

**3. The refiner weights** (about 13.5 GB; rounds 1 and 2 skipped them):

```bash
hf download sand-ai/MAGI-2-preview --revision 2dea51b64db47ee5b4402d36fd90829a0c58913b \
    --include "refiner/*" --local-dir $WORK/MAGI-2-preview
```

**4. A 1080p FastVideo repo.** PR 2's converter adds `transformer_2/` (the refiner) and `turbo_vae/`. Write it to a
**new** directory and keep `$WORK/MAGI-2-preview-FastVideo` as it is: the PR 3 code does not know the refiner, so
image-to-video must keep using the round-2 repo.

```bash
cd $WORK/fv-1080p
PYTHONPATH=$PWD python scripts/checkpoint_conversion/convert_magi2_to_fastvideo.py \
    --src $WORK/MAGI-2-preview --dst $WORK/MAGI-2-preview-FastVideo-r3 \
    --wan-vae-dir $WORK/MAGI-2-preview-FastVideo/vae
```

It must print `transformer_2/: ... refiner shards linked` and write `turbo_vae/`.

**5. A 4-GPU refiner config for SandAI's code.** The release's `configs/magi2_refiner.json` extends
`magi2_preview.json`; this copy extends the 4-GPU preview config used in rounds 1 and 2 instead:

```bash
python - <<'EOF'
import json, os
work = os.environ["WORK"]
cfg = json.load(open(f"{work}/magi2-official/configs/magi2_refiner.json"))
cfg["extends"] = f"{work}/magi2_preview_4gpu.json"
json.dump(cfg, open(f"{work}/magi2_refiner_4gpu.json", "w"), indent=2)
EOF
```

For every run, log GPU memory as in round 2, and stop the logger by its own PID afterwards:

```bash
nvidia-smi --query-gpu=index,memory.used --format=csv -l 5 > $DUMPS/<run>_mem.csv & MEMLOG=$!
# ... run ...
kill $MEMLOG
```

For the FastVideo 1080p runs, also log host memory (`free -g -s 10 > $DUMPS/<run>_host.txt &`, stopped the same
way): FastVideo keeps the idle DiT in pinned host memory.

## Runs, in this order

Settings for every run, as in round 2:

- SandAI runs inside the container, from `$WORK/magi2-official`, with the prefix
  `PYTHONPATH=$PWD MAGI2_CKPT_ROOT=$WORK/MAGI-2-preview PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_ALGO="^NVLS" MAGI2_TEXT_ENC_OFFLOAD_MODE=roundtrip`.
- FastVideo runs in the FastVideo venv with `unset PYTORCH_CUDA_ALLOC_CONF` and `CUDA_VISIBLE_DEVICES=0,1,2,3`.

### 1080p

**C3. SandAI, 1080p text-to-video, 100 steps** (the refiner adds its own 5 steps):

```bash
cd $WORK/magi2-official
PYTHONPATH=$PWD MAGI2_CKPT_ROOT=$WORK/MAGI-2-preview PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_ALGO="^NVLS" \
MAGI2_TEXT_ENC_OFFLOAD_MODE=roundtrip MAGI2_DUMP_DIR=$DUMPS/C3_official_1080p \
torchrun --nproc_per_node=4 $H/official_dump.py \
    --resolution 1080p --config $WORK/magi2_refiner_4gpu.json --prompt-file assets/sample_enhanced_t2v.json \
    --seed 42 --num-inference-steps 100 --output $DUMPS/C3_official_1080p 2>&1 | tee $DUMPS/C3_official_1080p.log
```

The offload line must read `text_enc=roundtrip preview=roundtrip refiner=roundtrip`, and the log must show
`[official_dump] saved refiner: start (1, 48, 63, 68, 120), noise (1, 48, 63, 68, 120), out (1, 48, 63, 68, 120)`.

**D3. FastVideo, refiner only, on C3's inputs.** The preview runs 2 steps only to load and warm up; its output is
then replaced by C3's preview latent (`MAGI2_INJECT_PREVIEW=1`), and the refiner re-noises with C3's noise. The refiner
and the Turbo VAE therefore see exactly C3's inputs. This takes minutes and also tells whether the 1080p decode fits.

```bash
unset PYTORCH_CUDA_ALLOC_CONF
cd $WORK/fv-1080p
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD MAGI2_REFINE=1 MAGI2_REPEAT=2 \
MAGI2_OFFICIAL_INPUTS=$DUMPS/C3_official_1080p/inputs.pt MAGI2_INJECT_TEXT=1 \
MAGI2_OFFICIAL_REFINER=$DUMPS/C3_official_1080p/refiner_inputs.pt MAGI2_INJECT_PREVIEW=1 \
MAGI2_DUMP_DIR=$DUMPS/D3_fv_refiner \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo-r3 4 2 $DUMPS/D3_fv_refiner 2>&1 \
    | tee $DUMPS/D3_fv_refiner.log
```

The log must show, for each request, `injected official noise`, `injected official prompt embeddings`,
`refiner starts from the official preview latent`, and once at the start `refiner noise from ...`.

**If D3 runs out of GPU memory while decoding** (after `refiner stage took`), that is an expected possible outcome,
not a failure of the run. PR 2 moves the preview DiT (about 60 GiB per GPU here) back to the GPU right after the
refiner, so it sits there during the Turbo VAE decode (about 36 GiB more). The release keeps it in host memory until
after decoding. Keep D3's log and memory CSV, then run **D3h**: D3 again with `MAGI2_PREVIEW_HOST_DURING_DECODE=1`,
into `D3h_fv_refiner`. Use that switch for E3 as well, and say in the report that it was needed.

If D3 runs out of memory anywhere else (in the refiner itself), stop the 1080p part and send the log.

**E3. FastVideo, full 1080p, on C3's noise and text.** 100 preview steps, C3's refiner noise, two requests:

```bash
cd $WORK/fv-1080p
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD MAGI2_REFINE=1 MAGI2_REPEAT=2 \
MAGI2_OFFICIAL_INPUTS=$DUMPS/C3_official_1080p/inputs.pt MAGI2_INJECT_TEXT=1 \
MAGI2_OFFICIAL_REFINER=$DUMPS/C3_official_1080p/refiner_inputs.pt \
MAGI2_DUMP_DIR=$DUMPS/E3_fv_1080p \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo-r3 4 100 $DUMPS/E3_fv_1080p 2>&1 \
    | tee $DUMPS/E3_fv_1080p.log
```

(With `MAGI2_PREVIEW_HOST_DURING_DECODE=1` if D3 needed it.) Then:

```bash
python $H/compare.py $DUMPS/C3_official_1080p $DUMPS/D3_fv_refiner/req0      --json $DUMPS/cmp_D3.json
python $H/compare.py $DUMPS/D3_fv_refiner/req0 $DUMPS/D3_fv_refiner/req1     --json $DUMPS/cmp_D3_floor.json
python $H/compare.py $DUMPS/C3_official_1080p $DUMPS/E3_fv_1080p/req0        --json $DUMPS/cmp_E3.json
python $H/compare.py $DUMPS/E3_fv_1080p/req0 $DUMPS/E3_fv_1080p/req1         --json $DUMPS/cmp_E3_floor.json
```

(`D3h_fv_refiner` in place of `D3_fv_refiner` if D3h ran.) In `cmp_D3`, ignore the `outputs.*` rows: D3's preview ran 2
steps, C3's 100.

### Image-to-video (540p)

**A4. SandAI, image-to-video, 100 steps,** with the release's own sample image and caption:

```bash
cd $WORK/magi2-official
PYTHONPATH=$PWD MAGI2_CKPT_ROOT=$WORK/MAGI-2-preview PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_ALGO="^NVLS" \
MAGI2_TEXT_ENC_OFFLOAD_MODE=roundtrip MAGI2_DUMP_DIR=$DUMPS/A4_official_i2v \
torchrun --nproc_per_node=4 $H/official_dump.py \
    --resolution 540p --config $WORK/magi2_preview_4gpu.json \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt \
    --seed 42 --num-inference-steps 100 --output $DUMPS/A4_official_i2v 2>&1 | tee $DUMPS/A4_official_i2v.log
```

The `saved inputs` line must end with `image (...)`.

**B4. FastVideo, image-to-video, its own conditioning, 2 steps,** on A4's noise. Only its `inputs.*` rows matter:
they compare the two sides' prompt embeddings, image latent and image special token. The prompt file
`assets/prompts/magi2_preview_i2v.txt` is a byte-for-byte copy of SandAI's `assets/sample_000.txt`. Note the repo:
the round-2 `MAGI-2-preview-FastVideo`, not `-r3`.

```bash
unset PYTORCH_CUDA_ALLOC_CONF
cd $WORK/fv-i2v
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD \
MAGI2_IMAGE=$WORK/magi2-official/assets/sample_000.jpeg MAGI2_PROMPT_FILE=assets/prompts/magi2_preview_i2v.txt \
MAGI2_OFFICIAL_INPUTS=$DUMPS/A4_official_i2v/inputs.pt MAGI2_DUMP_DIR=$DUMPS/B4_fv_i2v_own \
    python $H/fastvideo_dump.py $WORK/MAGI-2-preview-FastVideo 4 2 $DUMPS/B4_fv_i2v_own 2>&1 \
    | tee $DUMPS/B4_fv_i2v_own.log
```

**B4i. FastVideo, image-to-video, 100 steps, everything injected, two requests:** as B4, with `MAGI2_INJECT_TEXT=1
MAGI2_REPEAT=2`, `100` steps and `B4i_fv_i2v_inj` in place of `B4_fv_i2v_own`. The log must show
`injected official prompt embeddings and reference image` for each request. Then:

```bash
python $H/compare.py $DUMPS/A4_official_i2v $DUMPS/B4_fv_i2v_own             --json $DUMPS/cmp_B4.json
python $H/compare.py $DUMPS/A4_official_i2v $DUMPS/B4i_fv_i2v_inj/req0       --json $DUMPS/cmp_B4i.json
python $H/compare.py $DUMPS/B4i_fv_i2v_inj/req0 $DUMPS/B4i_fv_i2v_inj/req1   --json $DUMPS/cmp_B4i_floor.json
```

In `cmp_B4`, ignore `outputs.*` and `decoded_frames` (2 steps against 100). In `cmp_B4i`, `decoded_frames` compares
different decoders: at 540p SandAI decodes with the Turbo VAE, PR 3 with the Wan2.2 VAE.

### Text-encoder environment check (left over from round 2)

`text_env_check.py` runs SandAI's own Qwen3.5 encoder class in the current environment, on one GPU (about 60 GB), and
compares it with both round-2 text dumps. Run it twice, with the same arguments, changing only `--out`:

- **T1** in the FastVideo venv, `--out $DUMPS/T1_text_env_fastvideo.json`;
- **T2** in SandAI's container, `--out $DUMPS/T2_text_env_official.json`.

```bash
CUDA_VISIBLE_DEVICES=0 python $H/text_env_check.py \
    --official-repo $WORK/magi2-official \
    --text-encoder $WORK/MAGI-2-preview/text_encoder \
    --official-dump $WORK/dumps/official_s2_gputext/inputs.pt \
    --fastvideo-dump $WORK/dumps/fastvideo_s2_owntext/inputs.pt \
    --out $DUMPS/T1_text_env_fastvideo.json 2>&1 | tee $DUMPS/T1_text_env_fastvideo.log
```

## What each comparison answers

| Comparison | Question | Hoped for |
|---|---|---|
| `cmp_D3` `refiner_inputs.*` | Same preview latent and noise in, same starting latent? | `preview_latent` exact; `start_latent` exact or ≲1e-3 |
| `cmp_D3` `refiner_outputs.video` | Does the refiner match on identical inputs? | Within `cmp_D3_floor`, or ≲1e-2 if the floor is exact (the refiner is dense: no MoE atomics) |
| `cmp_D3` `decoded_frames` | Same 1080p frames? | The Turbo VAE port is bit-exact on a fixed latent, so this follows `refiner_outputs` |
| D3 / D3h finishing | Does PR 2 fit on 4× H100 94 GB as it is? Or only with the preview on the host during decoding? | Answered either way |
| `cmp_E3`, `cmp_E3_floor` | End to end at 1080p | `outputs.*` like round 2's 100 steps (≈0.44 / 0.3 floor); refiner rows within E3's floor |
| E3 `MAGI2_RESULT`, log | 1080p speed and memory on H100; second request warm | Seconds per preview and refiner step, the swap lines (`MAGI-2 refiner: ... in X s`), decode time |
| `cmp_B4` `inputs.*` | Do FastVideo's image latent and image token match SandAI's? | `image_special_tokens` exact; `image_latent` exact or ≲1e-2; `text` like round 2 |
| `cmp_B4i`, `cmp_B4i_floor` | Does image-to-video match on identical inputs? | `outputs.*` within the floor |
| T1 / T2 | Is round 2's 5.6e-2 text gap the environment or the implementation? | See the script's docstring |

## Then stop and send back

- Every `compare.py` output and JSON file, and every log, `*_mem.csv` and `*_host.txt`.
- `host_mem_at_start.txt`, `T1`/`T2` JSON files.
- From every dump folder: `decoded_frames.npz` and the `MAGI2_RESULT` lines. Videos: C3, `E3_fv_1080p/magi2_req0.mp4`,
  A4 and `B4i_fv_i2v_inj/magi2_req0.mp4`.
- **Not** the `.pt` files (several hundred MB per 1080p folder). Keep them on the node; they may be asked for later.

Pack everything into one `magi2_h100_r3.tgz`. If it is larger than 95 MB, split it (`split -b 90m magi2_h100_r3.tgz
magi2_h100_r3.tgz.part-`), since GitHub rejects files over 100 MB. Send it back the same way as round 2's results,
on a new branch `magi2-h100-results-r3`.

## Stop early if

- C3 or A4 runs out of memory: send the log and the memory CSV.
- D3 runs out of memory outside the decode, or D3h still runs out of memory: send the log, both CSVs and
  `free -g`, and skip E3.
- The host runs out of memory (a process killed without a Python error, or a pinned-memory allocation failure):
  send `host_mem_at_start.txt`, the `*_host.txt` log and the run's log.
- Any shape mismatch, any expected injection line missing from a log, or `pidfd_getfd` again.
