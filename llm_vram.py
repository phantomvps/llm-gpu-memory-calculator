#!/usr/bin/env python3
"""Estimate the GPU memory an LLM needs for inference: weights + KV cache + runtime overhead.

Rule of thumb, not a guarantee: real use depends on the runtime (llama.cpp, Ollama, vLLM), the exact
quantization and batch size. MIT licence. https://github.com/phantomvps/llm-gpu-memory-calculator
"""
import argparse

# name: (parameters in billions, layers, KV heads, head dimension), from the models' published configs
MODELS = {
    "llama-3.1-8b": (8.03, 32, 8, 128),
    "llama-3.1-70b": (70.6, 80, 8, 128),
    "qwen2.5-7b": (7.62, 28, 4, 128),
    "qwen2.5-14b": (14.7, 48, 8, 128),
    "qwen2.5-32b": (32.5, 64, 8, 128),
    "qwen2.5-72b": (72.7, 80, 8, 128),
    "mistral-7b": (7.25, 32, 8, 128),
}
# effective bits per weight, including quantization scales (GGUF Q4_K_M is about 4.8)
QUANT = {"q4": 4.8, "q5": 5.7, "q8": 8.5, "fp16": 16.0}
GPUS = [("NVIDIA T4", 16), ("NVIDIA L4", 24), ("NVIDIA A30", 24), ("NVIDIA L40S", 48), ("NVIDIA RTX6000", 48),
        ("AMD MI210", 64), ("NVIDIA H100", 80), ("NVIDIA H200", 141)]
OVERHEAD_GB = 1.0   # CUDA context, runtime buffers


def estimate(params_b, layers, kv_heads, head_dim, quant="q4", context=8192, users=1, kv_bits=16):
    weights = params_b * 1e9 * QUANT[quant] / 8 / 1024**3
    kv = 2 * layers * kv_heads * head_dim * context * users * (kv_bits / 8) / 1024**3
    return weights, kv, weights + kv + OVERHEAD_GB


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", nargs="?", choices=sorted(MODELS), help="a known model (or use --params with --layers etc.)")
    ap.add_argument("--params", type=float, help="parameters in billions, for a model not in the list")
    ap.add_argument("--layers", type=int, default=0); ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--quant", choices=sorted(QUANT), default="q4")
    ap.add_argument("--context", type=int, default=8192, help="tokens per conversation (default 8192)")
    ap.add_argument("--users", type=int, default=1, help="conversations at the same time")
    ap.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16, help="KV cache precision")
    ap.add_argument("--list", action="store_true", help="print a table for all known models")
    a = ap.parse_args()
    if a.list or not (a.model or a.params):
        print(f"{'model':<16}{'q4':>8}{'q8':>8}{'fp16':>8}   (GB, context {a.context}, {a.users} user)")
        for n, m in MODELS.items():
            print(f"{n:<16}" + "".join(f"{estimate(*m, q, a.context, a.users, a.kv_bits)[2]:>8.1f}" for q in ("q4", "q8", "fp16")))
        return
    if a.model:
        p, l, h, d = MODELS[a.model]
    else:
        if not a.layers:
            ap.error("--params needs --layers (and --kv-heads / --head-dim if they differ from 8 / 128)")
        p, l, h, d = a.params, a.layers, a.kv_heads, a.head_dim
    w, kv, tot = estimate(p, l, h, d, a.quant, a.context, a.users, a.kv_bits)
    print(f"weights {w:.1f} GB + KV cache {kv:.1f} GB + overhead {OVERHEAD_GB:.1f} GB = {tot:.1f} GB")
    fits = [g for g, mem in GPUS if mem >= tot * 1.05]
    print("smallest single card with room:", fits[0] if fits else "none: split over several cards")


if __name__ == "__main__":
    main()
