"""Run SandAI's MAGI-2 entry point unchanged and dump the preview sampler's inputs and outputs.

Launch from the official checkout root, with it on PYTHONPATH, exactly like
inference/pipeline/entry.py (all arguments are passed through):

    MAGI2_DUMP_DIR=dumps/official_s2 torchrun --nproc_per_node=8 official_dump.py \
        --resolution 540p --prompt-file assets/sample_enhanced_t2v.json --seed 42 \
        --num-inference-steps 2 --output dumps/official_s2

Global rank 0 writes ``inputs.pt`` (video/audio noise, prompt and negative-prompt
embeddings, timesteps) before denoising and ``outputs.pt`` (final video/audio
latents, before VAE decoding) after it. One prompt per run.
"""

import os
import sys

import torch
import torch.distributed as dist

DUMP_DIR = os.environ["MAGI2_DUMP_DIR"]

from inference.pipeline import sampler as _sampler  # noqa: E402

_original_sample = _sampler.Magi2PreviewSampler.sample


def _is_rank0() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def _sample(self, sampler_input):
    if _is_rank0():
        os.makedirs(DUMP_DIR, exist_ok=True)
        torch.save(
            {
                "video_noise": sampler_input.latent.detach().cpu(),
                "audio_noise": sampler_input.audio_latent.detach().cpu(),
                "text": sampler_input.txt_feat.detach().cpu(),
                "negative_text": sampler_input.null_txt_feat.detach().cpu(),
                "video_timesteps": torch.stack([torch.as_tensor(t).reshape(()) for t in sampler_input.video_t_list]).cpu(),
                "audio_timesteps": torch.stack([torch.as_tensor(t).reshape(()) for t in sampler_input.audio_t_list]).cpu(),
            }, os.path.join(DUMP_DIR, "inputs.pt"))
        print(f"[official_dump] saved inputs: video {tuple(sampler_input.latent.shape)}, "
              f"audio {tuple(sampler_input.audio_latent.shape)}, text {tuple(sampler_input.txt_feat.shape)}, "
              f"negative {tuple(sampler_input.null_txt_feat.shape)}, steps {len(sampler_input.video_t_list)}",
              flush=True)
    latent, audio_latent = _original_sample(self, sampler_input)
    if _is_rank0():
        torch.save({
            "video": latent.detach().cpu(),
            "audio": audio_latent.detach().cpu()
        }, os.path.join(DUMP_DIR, "outputs.pt"))
        print(f"[official_dump] saved outputs: video {tuple(latent.shape)}, audio {tuple(audio_latent.shape)}",
              flush=True)
    return latent, audio_latent


_sampler.Magi2PreviewSampler.sample = _sample

from inference.pipeline import entry  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = entry.__file__
    entry.main()
