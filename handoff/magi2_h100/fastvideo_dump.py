"""Run MAGI-2 through FastVideo's VideoGenerator and dump the denoiser's inputs and outputs.

    MAGI2_DUMP_DIR=dumps/fastvideo_s2 MAGI2_OFFICIAL_INPUTS=dumps/official_s2/inputs.pt \
        python fastvideo_dump.py <converted-model-dir> <num_gpus> <steps> <out_dir>

MAGI2_OFFICIAL_INPUTS (optional) replaces FastVideo's starting noise with the
official run's: SandAI draws it from the CUDA RNG, FastVideo from a CPU
generator, so the same seed gives different noise. By default FastVideo encodes
its own prompt embeddings and compare.py checks them against the official ones;
MAGI2_INJECT_TEXT=1 also replaces them with the official ones, which isolates
the DiT and sampler.

Rank 0 writes ``inputs.pt`` and ``outputs.pt`` with the same keys as
official_dump.py. The patch is applied at import time, so the spawned
FastVideo workers (which re-import this file as ``__mp_main__``) get it too.
"""

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from fastvideo.pipelines.basic.magi2 import stages as _stages

DUMP_DIR = os.environ.get("MAGI2_DUMP_DIR")
OFFICIAL_INPUTS = os.environ.get("MAGI2_OFFICIAL_INPUTS")
INJECT_TEXT = os.environ.get("MAGI2_INJECT_TEXT", "0") == "1"
if INJECT_TEXT and not OFFICIAL_INPUTS:
    raise SystemExit("MAGI2_INJECT_TEXT=1 needs MAGI2_OFFICIAL_INPUTS")
_original_forward = _stages.Magi2DenoisingStage.forward


def _is_rank0() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def _forward(self, batch, fastvideo_args):
    if OFFICIAL_INPUTS:
        ref = torch.load(OFFICIAL_INPUTS, map_location="cpu")
        for name, key in (("latents", "video_noise"), ("audio_latents", "audio_noise")):
            mine = getattr(batch, name)
            if tuple(mine.shape) != tuple(ref[key].shape):
                raise ValueError(f"{key}: official {tuple(ref[key].shape)} vs FastVideo {tuple(mine.shape)}")
            setattr(batch, name, ref[key].to(device=mine.device, dtype=mine.dtype))
        if _is_rank0():
            print(f"[fastvideo_dump] injected official noise from {OFFICIAL_INPUTS}", flush=True)
        if INJECT_TEXT:
            # Replace FastVideo's own prompt embeddings with the official ones, so the
            # comparison covers the DiT and sampler alone. The dump below then holds
            # the injected values, which confirms the injection.
            for name, key in (("prompt_embeds", "text"), ("negative_prompt_embeds", "negative_text")):
                embeds = getattr(batch, name)
                mine, theirs = embeds[0], ref[key]
                if theirs.numel() != mine.numel() or theirs.shape[-1] != mine.shape[-1]:
                    raise ValueError(f"{key}: official {tuple(theirs.shape)} vs FastVideo {tuple(mine.shape)}")
                embeds[0] = theirs.reshape(mine.shape).to(device=mine.device, dtype=mine.dtype)
            if _is_rank0():
                print("[fastvideo_dump] injected official prompt embeddings", flush=True)
    if DUMP_DIR and _is_rank0():
        os.makedirs(DUMP_DIR, exist_ok=True)
        torch.save(
            {
                "video_noise": batch.latents.detach().cpu(),
                "audio_noise": batch.audio_latents.detach().cpu(),
                "text": batch.prompt_embeds[0].detach().cpu(),
                "negative_text": batch.negative_prompt_embeds[0].detach().cpu(),
            }, os.path.join(DUMP_DIR, "inputs.pt"))
    start = time.time()
    batch = _original_forward(self, batch, fastvideo_args)
    if DUMP_DIR and _is_rank0():
        torch.save({
            "video": batch.latents.detach().cpu(),
            "audio": batch.audio_latents.detach().cpu()
        }, os.path.join(DUMP_DIR, "outputs.pt"))
        print(f"[fastvideo_dump] saved outputs after {time.time() - start:.1f}s of denoising", flush=True)
    return batch


_stages.Magi2DenoisingStage.forward = _forward


def main():
    from fastvideo import VideoGenerator

    model_path, num_gpus, steps, out_dir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    prompt_path = Path(os.environ.get("MAGI2_PROMPT_FILE", "assets/prompts/magi2_preview_t2v.json"))
    t0 = time.time()
    generator = VideoGenerator.from_pretrained(
        model_path,
        num_gpus=num_gpus,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )
    t1 = time.time()
    try:
        result = generator.generate({
            "prompt": prompt_path.read_text(),
            "sampling": {
                "seed": 42,
                "num_inference_steps": steps
            },
            "output": {
                "output_path": out_dir,
                "output_video_name": "magi2_preview_t2v",
                "save_video": True
            },
        })
    finally:
        generator.shutdown()
    print("MAGI2_RESULT",
          json.dumps({
              "load_s": round(t1 - t0, 1),
              "generation_time_s": result.generation_time,
              "peak_memory_mb": result.peak_memory_mb,
              "video_path": result.video_path,
          }),
          flush=True)


if __name__ == "__main__":
    main()
