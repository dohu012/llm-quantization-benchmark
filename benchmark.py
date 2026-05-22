"""
LLM Quantization Benchmark: FP16 vs INT8 (bitsandbytes) vs AWQ INT4
Hardware: NVIDIA T4 (Google Colab)
Model: Qwen/Qwen2.5-0.5B-Instruct

Install dependencies before running:
    pip install torch transformers accelerate bitsandbytes autoawq
"""

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from awq import AutoAWQForCausalLM

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_FP16 = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_AWQ  = "Qwen/Qwen2.5-0.5B-Instruct-AWQ"

TEST_PROMPTS = [
    "What is machine learning?",
    "Explain supervised vs unsupervised learning.",
    "Write a Python function to sort a list.",
    "What are challenges in NLP?",
    "Describe the transformer architecture.",
] * 4  # 20 prompts total

MAX_NEW_TOKENS = 128

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model(label: str):
    torch.cuda.reset_peak_memory_stats()
    if label == "FP16":
        return AutoModelForCausalLM.from_pretrained(
            MODEL_FP16, torch_dtype=torch.float16, device_map="auto"
        )
    elif label == "INT8":
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        return AutoModelForCausalLM.from_pretrained(
            MODEL_FP16, quantization_config=bnb_cfg, device_map="auto"
        )
    elif label == "AWQ":
        return AutoAWQForCausalLM.from_quantized(
            MODEL_AWQ, fuse_layers=False, device_map="auto"
        )
    else:
        raise ValueError(f"Unknown label: {label}")


def benchmark(model, tokenizer, prompts: list, max_new_tokens: int):
    model.eval()

    # Warm-up run (GPU has initialization overhead on first call)
    dummy = tokenizer(prompts[0], return_tensors="pt").to("cuda")
    with torch.no_grad():
        model.generate(**dummy, max_new_tokens=10, do_sample=False)

    latencies, tps_list = [], []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        elapsed = time.perf_counter() - t0
        new_tokens = out.shape[1] - inputs["input_ids"].shape[1]
        latencies.append(elapsed)
        tps_list.append(new_tokens / elapsed)

    return {
        "avg_latency_s": round(sum(latencies) / len(latencies), 3),
        "avg_tps":       round(sum(tps_list)  / len(tps_list),  1),
        "gpu_mem_gb":    round(torch.cuda.memory_allocated() / 1e9, 3),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_FP16)
    results = {}

    for label in ["FP16", "INT8", "AWQ"]:
        print(f"\n{'='*40}\nRunning: {label}\n{'='*40}")
        model = load_model(label)
        gpu_mem_loaded = torch.cuda.memory_allocated() / 1e9
        print(f"GPU memory after loading: {gpu_mem_loaded:.3f} GB")

        stats = benchmark(model, tokenizer, TEST_PROMPTS, MAX_NEW_TOKENS)
        results[label] = stats
        print(f"Avg latency : {stats['avg_latency_s']:.3f} s")
        print(f"Throughput  : {stats['avg_tps']:.1f} tok/s")
        print(f"GPU memory  : {stats['gpu_mem_gb']:.3f} GB")

        del model
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "="*55)
    print(f"{'Method':<8} {'Latency(s)':>12} {'tok/s':>8} {'VRAM(GB)':>10}")
    print("-"*55)
    baseline_tps = results["FP16"]["avg_tps"]
    baseline_mem = results["FP16"]["gpu_mem_gb"]
    for label, v in results.items():
        speedup  = v["avg_tps"] / baseline_tps
        mem_save = (1 - v["gpu_mem_gb"] / baseline_mem) * 100
        print(f"{label:<8} {v['avg_latency_s']:>12.3f} {v['avg_tps']:>8.1f} "
              f"{v['gpu_mem_gb']:>10.3f}  ({speedup:.2f}x, -{mem_save:.0f}% mem)")
    print("="*55)


if __name__ == "__main__":
    main()
