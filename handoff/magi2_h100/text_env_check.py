"""Run SandAI's Qwen3.5 encoder inside the FastVideo environment and compare its embeddings.

Round 2 found FastVideo's prompt embeddings 5.6e-2 (rel L2) from those of SandAI's
container, while on B200, in one environment, the two encoders were bit-identical.
This script separates the two possible causes. It runs SandAI's own encoder class
(``inference/model/qwen35.py``, unchanged) in the current Python environment on one
GPU and compares the result with both dumps:

    official module, this env  vs  FastVideo dump    -> implementation difference
    official module, this env  vs  official dump     -> environment difference

It imports nothing from FastVideo, so it also runs inside SandAI's container.
Usage (one free GPU, about 60 GB of GPU memory):

    CUDA_VISIBLE_DEVICES=0 python text_env_check.py \
        --official-repo $WORK/magi2-official \
        --text-encoder $WORK/MAGI-2-preview/text_encoder \
        --official-dump $DUMPS/official_s2_gputext/inputs.pt \
        --fastvideo-dump $DUMPS/fastvideo_s2_owntext/inputs.pt \
        --out $DUMPS/text_env_check.json
"""

import argparse
import ast
import importlib.util
import json
import platform
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import stats  # noqa: E402


def _versions() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda}
    for name in ("transformers", "tokenizers", "fla", "causal_conv1d", "flash_attn"):
        try:
            module = __import__(name)
            info[name] = getattr(module, "__version__", "installed")
        except Exception:
            info[name] = None
    info["gpu"] = torch.cuda.get_device_name(0)
    info["cublas_tf32"] = torch.backends.cuda.matmul.allow_tf32
    info["bf16_reduced_precision_reduction"] = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    return info


def _official_negative_prompt(repo: Path) -> str:
    """Rebuild DEFAULT_NEGATIVE_PROMPT from inference_engine.py without importing it (it needs SandAI's runtime)."""
    tree = ast.parse((repo / "inference" / "pipeline" / "inference_engine.py").read_text())
    text = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "DEFAULT_NEGATIVE_PROMPT"
                                                for t in node.targets):
            text = ast.literal_eval(node.value)
        elif isinstance(node, ast.AugAssign) and getattr(node.target, "id", None) == "DEFAULT_NEGATIVE_PROMPT":
            text += ast.literal_eval(node.value)
    if not text:
        raise RuntimeError("DEFAULT_NEGATIVE_PROMPT not found")
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-repo", required=True)
    parser.add_argument("--text-encoder", required=True)
    parser.add_argument("--official-dump")
    parser.add_argument("--fastvideo-dump")
    parser.add_argument("--save", help="also save this environment's embeddings (same keys as inputs.pt)")
    parser.add_argument("--prompt-file", default=None, help="default: <official-repo>/assets/sample_enhanced_t2v.json")
    parser.add_argument("--out")
    args = parser.parse_args()

    # Load qwen35.py by path: it only needs torch, tokenizers and transformers.
    path = Path(args.official_repo) / "inference" / "model" / "qwen35.py"
    spec = importlib.util.spec_from_file_location("magi2_official_qwen35", path)
    qwen35 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qwen35)

    prompt_file = Path(args.prompt_file or Path(args.official_repo) / "assets" / "sample_enhanced_t2v.json")
    prompt = prompt_file.read_text().strip()  # as entry.py reads --prompt-file
    negative = _official_negative_prompt(Path(args.official_repo))

    versions = _versions()
    print("[text_env_check] environment:", json.dumps(versions), flush=True)
    encoder = qwen35.Qwen35TextEncoder(args.text_encoder, device="cuda", precision=torch.bfloat16, skip_layer=2)
    # The engine casts the embedding to the DiT dtype (bf16) before use.
    here = {
        "text": encoder.encode(prompt).to(torch.bfloat16).cpu(),
        "negative_text": encoder.encode(negative).to(torch.bfloat16).cpu(),
    }
    del encoder
    torch.cuda.empty_cache()

    if args.save:
        torch.save(here, args.save)
    report = {"environment": versions}
    for label, dump in (("vs_fastvideo_dump", args.fastvideo_dump), ("vs_official_dump", args.official_dump)):
        if not dump:
            continue
        other = torch.load(dump, map_location="cpu")
        for key in ("text", "negative_text"):
            result = stats(here[key], other[key])
            report[f"{label}.{key}"] = result
            print(f"[text_env_check] official module in this env {label}.{key}: {result}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
