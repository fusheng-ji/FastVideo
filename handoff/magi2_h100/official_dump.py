"""Run SandAI's MAGI-2 entry point unchanged and dump the samplers' inputs and outputs.

Launch from the official checkout root, with it on PYTHONPATH, exactly like
inference/pipeline/entry.py (all arguments are passed through):

    MAGI2_DUMP_DIR=dumps/official_s2 torchrun --nproc_per_node=4 official_dump.py \
        --resolution 540p --config magi2_preview_4gpu.json --prompt-file assets/sample_enhanced_t2v.json \
        --seed 42 --num-inference-steps 2 --output dumps/official_s2

Global rank 0 writes:

- ``inputs.pt``: video/audio noise, prompt and negative-prompt embeddings, timesteps and, for image-to-video, the
  reference-image latent (``image_latent``) and its special-token embedding (``image_special_tokens``).
- ``outputs.pt``: the preview sampler's final video/audio latents.
- 1080p only: ``refiner_inputs.pt`` (the preview latent going in, the refiner's re-noising ``noise`` and the
  upsampled, re-noised ``start_latent``) and ``refiner_outputs.pt`` (the refined video latent).
- ``decoded_frames.npz``: eight evenly spaced decoded frames, uint8, before video encoding.

One prompt per run.
"""

import os
import sys

import numpy as np
import torch
import torch.distributed as dist

DUMP_DIR = os.environ["MAGI2_DUMP_DIR"]
NUM_SAVED_FRAMES = 8

from inference.pipeline import inference_engine as _engine  # noqa: E402
from inference.pipeline import sampler as _sampler  # noqa: E402

_original_sample = _sampler.Magi2PreviewSampler.sample
_original_refine = _engine.Magi2InferenceEngine.evaluate_magi2_refiner_with_latent
_original_refiner_forward = _engine.Magi2InferenceEngine._forward_magi2_refiner
_original_decode_video = _engine.Magi2InferenceEngine.decode_video


def _is_rank0() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def _save(name: str, tensors: dict) -> None:
    if _is_rank0():
        os.makedirs(DUMP_DIR, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in tensors.items() if v is not None}, os.path.join(DUMP_DIR, name))


def _sample(self, sampler_input):
    image = getattr(sampler_input, "ref_image_feat", None)
    _save(
        "inputs.pt", {
            "video_noise": sampler_input.latent,
            "audio_noise": sampler_input.audio_latent,
            "text": sampler_input.txt_feat,
            "negative_text": sampler_input.null_txt_feat,
            "video_timesteps": torch.stack([torch.as_tensor(t).reshape(()) for t in sampler_input.video_t_list]),
            "audio_timesteps": torch.stack([torch.as_tensor(t).reshape(()) for t in sampler_input.audio_t_list]),
            "image_latent": image,
            "image_special_tokens": getattr(sampler_input, "ref_image_special_token_embedding", None),
        })
    if _is_rank0():
        print(f"[official_dump] saved inputs: video {tuple(sampler_input.latent.shape)}, "
              f"audio {tuple(sampler_input.audio_latent.shape)}, text {tuple(sampler_input.txt_feat.shape)}, "
              f"negative {tuple(sampler_input.null_txt_feat.shape)}, steps {len(sampler_input.video_t_list)}" +
              (f", image {tuple(image.shape)}" if image is not None else ""),
              flush=True)
    latent, audio_latent = _original_sample(self, sampler_input)
    _save("outputs.pt", {"video": latent, "audio": audio_latent})
    if _is_rank0():
        print(f"[official_dump] saved outputs: video {tuple(latent.shape)}, audio {tuple(audio_latent.shape)}",
              flush=True)
    return latent, audio_latent


def _refine(self, *args, **kwargs):
    # The re-noising noise is the first ``torch.randn_like`` of the call; the
    # starting latent is what the first refiner forward receives.
    preview = kwargs.get("latent_video", args[2] if len(args) > 2 else None)
    captured = {}
    original_randn_like = torch.randn_like

    def randn_like(*a, **k):
        out = original_randn_like(*a, **k)
        captured.setdefault("noise", out.detach().clone())
        return out

    def forward(engine, latent_video, *a, **k):
        captured.setdefault("start_latent", latent_video.detach().clone())
        return _original_refiner_forward(engine, latent_video, *a, **k)

    torch.randn_like = randn_like
    _engine.Magi2InferenceEngine._forward_magi2_refiner = forward
    try:
        latent, audio = _original_refine(self, *args, **kwargs)
    finally:
        torch.randn_like = original_randn_like
        _engine.Magi2InferenceEngine._forward_magi2_refiner = _original_refiner_forward
    _save("refiner_inputs.pt", {"preview_latent": preview, **captured})
    _save("refiner_outputs.pt", {"video": latent})
    if _is_rank0():
        print(
            f"[official_dump] saved refiner: start {tuple(captured['start_latent'].shape)}, "
            f"noise {tuple(captured['noise'].shape) if 'noise' in captured else None}, out {tuple(latent.shape)}",
            flush=True)
    return latent, audio


def _decode_video(self, latent):
    result = _original_decode_video(self, latent)
    if result is not None and _is_rank0():
        frames = result[0]  # [T, H, W, 3] uint8
        idx = np.linspace(0, frames.shape[0] - 1, NUM_SAVED_FRAMES).round().astype(int)
        os.makedirs(DUMP_DIR, exist_ok=True)
        np.savez_compressed(os.path.join(DUMP_DIR, "decoded_frames.npz"), frames=frames[idx], index=idx)
        print(f"[official_dump] saved decoded frames {idx.tolist()} of {frames.shape}", flush=True)
    return result


_sampler.Magi2PreviewSampler.sample = _sample
_engine.Magi2InferenceEngine.evaluate_magi2_refiner_with_latent = _refine
_engine.Magi2InferenceEngine.decode_video = _decode_video

from inference.pipeline import entry  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = entry.__file__
    entry.main()
