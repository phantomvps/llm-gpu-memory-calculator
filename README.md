# LLM GPU memory calculator

**Online version (no install):** https://phantomvps.com/llm-gpu-calculator

How much GPU memory does a model need to run? This small Python script (no dependencies) adds up the three parts:

- **weights**: parameters x bits per weight (4-bit GGUF Q4_K_M is about 4.8 bits)
- **KV cache**: grows with context length and the number of conversations at the same time
- **overhead**: about 1 GB for the CUDA context and runtime buffers

```
python3 llm_vram.py --list
python3 llm_vram.py llama-3.1-70b
python3 llm_vram.py llama-3.1-70b --users 8 --context 16384
python3 llm_vram.py qwen2.5-32b --quant q8
python3 llm_vram.py --params 12 --layers 40 --kv-heads 8 --head-dim 128
```

Example output:

```
weights 39.5 GB + KV cache 2.5 GB + overhead 1.0 GB = 43.0 GB
smallest single card with room: NVIDIA L40S
```

## Table (context 8192 tokens, one conversation)

| Model | 4-bit | 8-bit | fp16 |
|---|---|---|---|
| llama-3.1-8b | 6.5 GB | 9.9 GB | 17.0 GB |
| llama-3.1-70b | 43.0 GB | 73.4 GB | 135.0 GB |
| qwen2.5-7b | 5.7 GB | 9.0 GB | 15.6 GB |
| qwen2.5-14b | 10.7 GB | 17.0 GB | 29.9 GB |
| qwen2.5-32b | 21.2 GB | 35.2 GB | 63.5 GB |
| qwen2.5-72b | 44.1 GB | 75.4 GB | 138.9 GB |
| mistral-7b | 6.1 GB | 9.2 GB | 15.5 GB |

## Rule of thumb

About **0.6 GB per billion parameters** in 4 bits, plus room for the conversation. Many users with long conversations can need as much memory for the KV cache as for the weights.

These are estimates. The real number depends on the runtime (llama.cpp, Ollama, vLLM), the quantization and the batch size. vLLM reserves most of the card's memory by default (`--gpu-memory-utilization`).

## Cards and memory

T4 16 GB · L4 24 GB · A30 24 GB · L40S 48 GB · MI210 64 GB · H100 80 GB · H200 141 GB

Which card for which model, with monthly server prices: [GPU server for LLMs](https://phantomvps.com/gpu-server-for-llm?ref=github). Maintained by [PhantomVPS](https://phantomvps.com/?ref=github).

## Licence

MIT
