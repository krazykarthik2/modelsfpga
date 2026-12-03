"""
Export ALL 226 ternary layers of tiiuae/Falcon-E-3B-Instruct for real PYNQ-Z1 / FPGA deployment:
- Packs ternary weights {-1, 0, +1} at 2 bits/weight (4 weights/byte) -> output/falcon_ternary.bin
- Offloads FP16 embedding table -> output/falcon_embed_fp16.bin (SD card, per Hummingbird)
- Writes layer offsets & shapes -> output/falcon_manifest.json
"""
import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODEL_ID = "tiiuae/Falcon-E-3B-Instruct"
os.makedirs("output", exist_ok=True)

print(f"Loading {MODEL_ID}...")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)

# 1. Offload embedding table to SD/disk
emb = model.get_input_embeddings().weight.detach().cpu().to(torch.float16).numpy()
emb.tofile("output/falcon_embed_fp16.bin")
print(f"Saved output/falcon_embed_fp16.bin ({os.path.getsize('output/falcon_embed_fp16.bin') / 1e6:.1f} MB)")

# 2. Pack all 226 ternary linear layers (2 bits/weight: 00=0, 01=+1, 11=-1)
manifest = {"model": MODEL_ID, "emb_shape": list(emb.shape), "layers": []}
with open("output/falcon_ternary.bin", "wb") as f_bin:
    for name, mod in model.named_modules():
        if hasattr(mod, "weight") and mod.weight.ndim == 2 and "embed" not in name:
            w_fp = mod.weight.detach().cpu().numpy()
            thresh = 0.5 * float(np.mean(np.abs(w_fp)))
            w_tern = np.where(w_fp > thresh, 1, np.where(w_fp < -thresh, 3, 0)).astype(np.uint8).reshape(-1)
            pad = (-len(w_tern)) % 4
            if pad:
                w_tern = np.pad(w_tern, (0, pad))
            packed = (w_tern[0::4] | (w_tern[1::4] << 2) | (w_tern[2::4] << 4) | (w_tern[3::4] << 6)).astype(np.uint8)
            offset = f_bin.tell()
            raw = packed.tobytes()
            f_bin.write(raw)
            manifest["layers"].append({
                "name": name,
                "shape": list(w_fp.shape),
                "offset": offset,
                "nbytes": len(raw),
                "scale": float(np.mean(np.abs(w_fp))),
            })

with open("output/falcon_manifest.json", "w") as f_man:
    json.dump(manifest, f_man, indent=2)

print(f"Exported {len(manifest['layers'])} layers -> output/falcon_ternary.bin ({os.path.getsize('output/falcon_ternary.bin') / 1e6:.1f} MB)")
