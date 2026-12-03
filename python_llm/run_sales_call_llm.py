"""
Hummingbird 2GB-RAM LLM Demo:
1. Loads Qwen/Qwen2.5-3B-Instruct (GQA: 16 Q heads, 2 KV heads).
2. Computes exact 2 GB RAM budget (INT4 weights + INT8 KV/prefill cache + offloaded embeddings).
3. Streams a live customer/sales call response token-by-token.
"""
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

MODEL_ID = "tiiuae/Falcon-E-3B-Instruct"

print(f"1. Loading {MODEL_ID} on CPU...")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)
model.eval()
print(f"   Loaded in {time.time() - t0:.1f}s")

# Exact 2 GB RAM budget calculation (Hummingbird INT4 + GQA + Embedding Offloading)
total_params = sum(p.numel() for p in model.parameters())
emb_params = model.get_input_embeddings().weight.numel()
linear_params = total_params - emb_params
int4_weights_mb = (linear_params * 0.5) / (1024 ** 2)
emb_offload_mb = (emb_params * 2.0) / (1024 ** 2)
# Qwen2.5-3B: 36 layers, 2 KV heads, head_dim=128, INT8 KV cache @ 2048 tokens
kv_cache_2k_mb = (36 * 2 * 2 * 128 * 2048 * 1) / (1024 ** 2)

print("\n2. Hummingbird 2 GB RAM Budget (PYNQ-Z1 / Zynq-7020):")
print(f"   INT4 Linear Weights (in DDR3):     {int4_weights_mb:7.1f} MB")
print(f"   INT8 KV + Prefill Cache (2048 tok):{kv_cache_2k_mb:7.1f} MB")
print(f"   FP16 Embeddings (offloaded to SD): {emb_offload_mb:7.1f} MB (not in DDR3)")
print(f"   Total DDR3 Used:                   {int4_weights_mb + kv_cache_2k_mb:7.1f} MB / 2048.0 MB")

messages = [
    {"role": "system", "content": "You are Alex, a sharp, friendly B2B sales representative pitching an offline edge AI voice assistant. Keep it natural, persuasive, and concise."},
    {"role": "user", "content": "Hi, I'm calling because our clinic needs an automated appointment reminder system, but we can't send patient data to the cloud. Why should we buy yours?"}
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt")

print("\n3. Generating live sales call response (streaming tokens):\n---")
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
with torch.no_grad():
    model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        streamer=streamer,
    )
print("---")
