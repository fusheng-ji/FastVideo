"""Run MAGI-2 through FastVideo's VideoGenerator and dump the samplers' inputs and outputs.

    MAGI2_DUMP_DIR=dumps/fastvideo_s2 MAGI2_OFFICIAL_INPUTS=dumps/official_s2/inputs.pt \
        python fastvideo_dump.py <converted-model-dir> <num_gpus> <steps> <out_dir>

Environment (all optional except MAGI2_DUMP_DIR):

MAGI2_OFFICIAL_INPUTS   An official run's inputs.pt. Replaces FastVideo's starting noise with the official
                        noise: SandAI draws it from the CUDA RNG, FastVideo from a CPU generator.
MAGI2_INJECT_TEXT=1     Also replace the prompt and negative-prompt embeddings, and for image-to-video the
                        reference-image latent and its special-token embedding, with the official ones.
MAGI2_REFINE=1          1080p: load the refiner and the Turbo VAE (refine_enabled=True).
MAGI2_OFFICIAL_REFINER  An official run's refiner_inputs.pt. The refiner re-noises with the official noise.
MAGI2_INJECT_PREVIEW=1  With MAGI2_OFFICIAL_REFINER: also start the refiner from the official preview latent,
                        so the refiner is compared on identical inputs whatever the preview did.
MAGI2_IMAGE             Image-to-video: path of the reference image.
MAGI2_PROMPT_FILE       Prompt file (default assets/prompts/magi2_preview_t2v.json).
MAGI2_PREVIEW_HOST_DURING_DECODE=1
                        1080p: keep the preview DiT in host memory until the Turbo VAE decode is done, as the
                        release does, instead of moving it back to the GPU straight after the refiner (PR 2's
                        behaviour). Only for measuring whether that is what makes 1080p fit on 80-94 GB cards.
MAGI2_STACK_EVERY=S     Every S seconds (default 600; 0 turns it off), each process (the main one and every
                        worker) appends the Python stacks of all its threads to $MAGI2_DUMP_DIR/stacks_<pid>.txt.
                        Uses faulthandler, so it works where py-spy cannot attach (ptrace_scope=2).
MAGI2_REPEAT=N          Generate N times in one process (default 1). Request k dumps into
                        $MAGI2_DUMP_DIR/req<k>; with N=1 it dumps into $MAGI2_DUMP_DIR itself. Repeats measure
                        FastVideo's run-to-run noise and the timing of a request after the first.

Rank 0 writes, per request: ``inputs.pt`` and ``outputs.pt`` (preview sampler, same keys as
official_dump.py), with the refiner ``refiner_inputs.pt`` and ``refiner_outputs.pt``, and
``decoded_frames.npz`` (eight evenly spaced decoded frames, uint8, as the release converts them).
The patches are applied at import time, so the spawned FastVideo workers (which re-import this file
as ``__mp_main__``) get them too.
"""

import faulthandler
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from fastvideo.pipelines.basic.magi2 import stages as _stages
from fastvideo.pipelines.stages import DecodingStage as _DecodingStage

try:  # The 1080p refiner and Turbo VAE exist from PR 2 (new-model/magi2-1080p) on.
    from fastvideo.pipelines.basic.magi2 import refiner as _refiner
except ImportError:
    _refiner = None

DUMP_ROOT = os.environ.get("MAGI2_DUMP_DIR")
REPEAT = int(os.environ.get("MAGI2_REPEAT", "1"))
OFFICIAL_INPUTS = os.environ.get("MAGI2_OFFICIAL_INPUTS")
INJECT_TEXT = os.environ.get("MAGI2_INJECT_TEXT", "0") == "1"
OFFICIAL_REFINER = os.environ.get("MAGI2_OFFICIAL_REFINER")
INJECT_PREVIEW = os.environ.get("MAGI2_INJECT_PREVIEW", "0") == "1"
PREVIEW_HOST_DURING_DECODE = os.environ.get("MAGI2_PREVIEW_HOST_DURING_DECODE", "0") == "1"
if INJECT_TEXT and not OFFICIAL_INPUTS:
    raise SystemExit("MAGI2_INJECT_TEXT=1 needs MAGI2_OFFICIAL_INPUTS")
if INJECT_PREVIEW and not OFFICIAL_REFINER:
    raise SystemExit("MAGI2_INJECT_PREVIEW=1 needs MAGI2_OFFICIAL_REFINER")
REF_TOKENS_KEY = getattr(_stages, "REF_SPECIAL_TOKENS_KEY", None)
STACK_EVERY = int(os.environ.get("MAGI2_STACK_EVERY", "600"))
# A worker killed by a fatal signal (SIGSEGV, SIGABRT, ...) prints its Python stack to stderr, i.e. into the log.
faulthandler.enable(all_threads=True)
if DUMP_ROOT and STACK_EVERY > 0:
    # Runs at import, so in every spawned worker too. The file must stay open for faulthandler.
    os.makedirs(DUMP_ROOT, exist_ok=True)
    _stack_path = os.path.join(DUMP_ROOT, f"stacks_{os.getpid()}.txt")
    _stack_file = open(_stack_path, "a")  # noqa: SIM115
    faulthandler.dump_traceback_later(STACK_EVERY, repeat=True, file=_stack_file)
NUM_SAVED_FRAMES = 8

# Each worker counts the requests it has denoised; every hook of a request writes to that request's folder.
_request = {"index": -1}
# With MAGI2_PREVIEW_HOST_DURING_DECODE=1: the preview's host swap and device, held until the decode is done.
_held_preview = {}


def _is_rank0() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def _dump_dir() -> str | None:
    if not DUMP_ROOT:
        return None
    path = DUMP_ROOT if REPEAT == 1 else os.path.join(DUMP_ROOT, f"req{_request['index']}")
    os.makedirs(path, exist_ok=True)
    return path


def _save(name: str, tensors: dict) -> None:
    path = _dump_dir()
    if path and _is_rank0():
        torch.save({k: v.detach().cpu() for k, v in tensors.items() if v is not None}, os.path.join(path, name))


# ------------------------------------------------------------------ preview sampler
_original_denoise = _stages.Magi2DenoisingStage.forward


def _denoise(self, batch, fastvideo_args):
    _request["index"] += 1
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
            for name, key in (("prompt_embeds", "text"), ("negative_prompt_embeds", "negative_text")):
                embeds = getattr(batch, name)
                mine, theirs = embeds[0], ref[key]
                if theirs.numel() != mine.numel() or theirs.shape[-1] != mine.shape[-1]:
                    raise ValueError(f"{key}: official {tuple(theirs.shape)} vs FastVideo {tuple(mine.shape)}; "
                                     "the prompts differ (check MAGI2_PROMPT_FILE)")
                embeds[0] = theirs.reshape(mine.shape).to(device=mine.device, dtype=mine.dtype)
            if "image_latent" in ref:
                mine = getattr(batch, "image_latent", None)
                if mine is None:
                    raise ValueError("the official run has a reference image but this run has none (MAGI2_IMAGE)")
                theirs = ref["image_latent"]
                if theirs.numel() != mine.numel():
                    raise ValueError(f"image_latent: official {tuple(theirs.shape)} vs FastVideo {tuple(mine.shape)}")
                batch.image_latent = theirs.reshape(mine.shape).to(device=mine.device, dtype=mine.dtype)
                mine = batch.extra[REF_TOKENS_KEY]
                theirs = ref["image_special_tokens"]
                if theirs.numel() != mine.numel():
                    raise ValueError(f"image_special_tokens: official {tuple(theirs.shape)} vs FastVideo "
                                     f"{tuple(mine.shape)}")
                batch.extra[REF_TOKENS_KEY] = theirs.reshape(mine.shape).to(device=mine.device, dtype=mine.dtype)
            if _is_rank0():
                print("[fastvideo_dump] injected official prompt embeddings" +
                      (" and reference image" if "image_latent" in ref else ""),
                      flush=True)
    image_latent = getattr(batch, "image_latent", None)
    _save(
        "inputs.pt", {
            "video_noise": batch.latents,
            "audio_noise": batch.audio_latents,
            "text": batch.prompt_embeds[0],
            "negative_text": batch.negative_prompt_embeds[0],
            "image_latent": image_latent,
            "image_special_tokens": batch.extra.get(REF_TOKENS_KEY) if image_latent is not None else None,
        })
    start = time.time()
    batch = _original_denoise(self, batch, fastvideo_args)
    _save("outputs.pt", {"video": batch.latents, "audio": batch.audio_latents})
    if _is_rank0():
        print(f"[fastvideo_dump] request {_request['index']}: preview denoising took {time.time() - start:.1f}s",
              flush=True)
    return batch


_stages.Magi2DenoisingStage.forward = _denoise

# ------------------------------------------------------------------ decoded frames
_decoding = {"depth": 0}


def _wrap_decode(original):
    # The 1080p Magi2DecodingStage falls back to DecodingStage.decode for the Wan VAE: save once, outermost.
    def decode(self, latents, fastvideo_args):
        if _decoding["depth"] == 0 and _is_rank0():
            print(f"[fastvideo_dump] request {_request['index']}: decoding starts", flush=True)
        _decoding["depth"] += 1
        decode_started = time.time()
        try:
            image = original(self, latents, fastvideo_args)
            if _decoding["depth"] == 1 and torch.cuda.is_available():
                torch.cuda.synchronize()
        finally:
            _decoding["depth"] -= 1
        decode_s = time.time() - decode_started
        path = _dump_dir()
        if _decoding["depth"] == 0 and path and _is_rank0():
            # As the release: [0, 1] float -> uint8 by truncation, [T, H, W, 3]. Pick the frames on the GPU
            # first: copying a whole 1080p clip (6.2 GB as float) to the host stalled rank 0 in round 3.
            started = time.time()
            idx = np.linspace(0, image.shape[2] - 1, NUM_SAVED_FRAMES).round().astype(int)
            picked = image[0][:, torch.as_tensor(idx, device=image.device)]
            frames = picked.float().clamp(0, 1).permute(1, 2, 3, 0).mul(255).to(torch.uint8).cpu().numpy()
            np.savez_compressed(os.path.join(path, "decoded_frames.npz"), frames=frames, index=idx)
            print(
                f"[fastvideo_dump] request {_request['index']}: decoded {tuple(image.shape)} in {decode_s:.1f}s "
                f"(cuDNN {torch.backends.cudnn.version()}), saved frames {idx.tolist()} in {time.time() - started:.1f}s",
                flush=True)
        if _decoding["depth"] == 0 and _held_preview:
            started = time.time()
            _held_preview["swap"].to_device(_held_preview["device"])
            _held_preview.clear()
            if _is_rank0():
                print(f"[fastvideo_dump] preview DiT back to GPU after decoding in {time.time() - started:.1f}s",
                      flush=True)
        return image

    return decode


_DecodingStage.decode = _wrap_decode(_DecodingStage.decode)

# ------------------------------------------------------------------ refiner and Turbo VAE (PR 2 on)
if _refiner is not None:
    _original_refine = _refiner.Magi2RefinerStage.forward
    _original_refine_sample = _refiner.Magi2RefinerStage._sample

    def _refine(self, batch, fastvideo_args):
        preview = batch.latents
        if OFFICIAL_REFINER:
            ref = torch.load(OFFICIAL_REFINER, map_location="cpu")
            if INJECT_PREVIEW:
                theirs = ref["preview_latent"]
                if theirs.numel() != preview.numel():
                    raise ValueError(f"preview_latent: official {tuple(theirs.shape)} vs FastVideo "
                                     f"{tuple(preview.shape)}")
                batch.latents = theirs.reshape(preview.shape).to(device=preview.device, dtype=preview.dtype)
                if _is_rank0():
                    print("[fastvideo_dump] refiner starts from the official preview latent", flush=True)
        self._fv_dump_preview = batch.latents
        start = time.time()
        batch = _original_refine(self, batch, fastvideo_args)
        _save("refiner_outputs.pt", {"video": batch.latents})
        if PREVIEW_HOST_DURING_DECODE and self._preview_swap is not None:
            # PR 2 has just moved the preview back to the GPU; send it to the host again until after decoding.
            started = time.time()
            self._preview_swap.to_host()
            _held_preview.update(swap=self._preview_swap, device=_refiner.get_local_torch_device())
            torch.cuda.empty_cache()
            if _is_rank0():
                print(f"[fastvideo_dump] preview DiT held on host for decoding ({time.time() - started:.1f}s)",
                      flush=True)
        if _is_rank0():
            print(f"[fastvideo_dump] request {_request['index']}: refiner stage took {time.time() - start:.1f}s",
                  flush=True)
        return batch

    def _refine_sample(self, latent, *args, **kwargs):
        # ``latent`` is the upsampled, re-noised starting latent.
        _save("refiner_inputs.pt", {"preview_latent": self._fv_dump_preview, "start_latent": latent})
        return _original_refine_sample(self, latent, *args, **kwargs)

    _refiner.Magi2RefinerStage.forward = _refine
    _refiner.Magi2RefinerStage._sample = _refine_sample
    _refiner.Magi2DecodingStage.decode = _wrap_decode(_refiner.Magi2DecodingStage.decode)


def _official_refiner_noise(out_dir: str) -> str | None:
    """Write the official refiner noise to a plain tensor file for ``refine_noise_path``."""
    if not OFFICIAL_REFINER:
        return None
    noise = torch.load(OFFICIAL_REFINER, map_location="cpu")["noise"]
    path = os.path.join(out_dir, "official_refiner_noise.pt")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(noise.float().contiguous(), path)
    print(f"[fastvideo_dump] refiner noise from {OFFICIAL_REFINER}: {tuple(noise.shape)}", flush=True)
    return path


def main():
    from fastvideo import VideoGenerator

    model_path, num_gpus, steps, out_dir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    prompt_path = Path(os.environ.get("MAGI2_PROMPT_FILE", "assets/prompts/magi2_preview_t2v.json"))
    image = os.environ.get("MAGI2_IMAGE")
    refine = os.environ.get("MAGI2_REFINE", "0") == "1"
    kwargs = {}
    if refine:
        kwargs["refine_enabled"] = True
        noise_path = _official_refiner_noise(out_dir)
        if noise_path:
            kwargs["refine_noise_path"] = noise_path
    t0 = time.time()
    generator = VideoGenerator.from_pretrained(
        model_path,
        num_gpus=num_gpus,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
        **kwargs,
    )
    load_s = time.time() - t0
    try:
        for k in range(REPEAT):
            request = {
                # The release strips the prompt file (entry.py); JSON prompts are unaffected.
                "prompt": prompt_path.read_text().strip(),
                "sampling": {
                    "seed": 42,
                    "num_inference_steps": steps
                },
                "output": {
                    "output_path": out_dir,
                    "output_video_name": "magi2" + (f"_req{k}" if REPEAT > 1 else ""),
                    "save_video": True
                },
            }
            if image:
                request["inputs"] = {"image_path": image}
            t1 = time.time()
            result = generator.generate(request)
            print("MAGI2_RESULT",
                  json.dumps({
                      "request": k,
                      "load_s": round(load_s, 1),
                      "request_wall_s": round(time.time() - t1, 1),
                      "generation_time_s": result.generation_time,
                      "peak_memory_mb": result.peak_memory_mb,
                      "video_path": result.video_path,
                  }),
                  flush=True)
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
