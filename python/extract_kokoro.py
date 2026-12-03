"""
Extract Kokoro-82M weights, quantize Linear/Conv1d layers to INT8,
and generate golden.wav on CPU for FPGA verification.
"""
import json
import os
import struct
import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

os.makedirs("output", exist_ok=True)

TEXT = "Hello, this is Kokoro running on PYNQ FPGA."
VOICE = "af_heart"

print("1. Loading Kokoro-82M pipeline on CPU...")
pipeline = KPipeline(lang_code="a", device="cpu")

print(f"2. Running golden CPU inference for: {TEXT!r}")
audio_chunks = []
for _, _, audio in pipeline(TEXT, voice=VOICE, speed=1.0):
    audio_chunks.append(audio)

golden_audio = np.concatenate(audio_chunks)
sf.write("output/golden.wav", golden_audio, 24000)
print(f"   Saved output/golden.wav ({len(golden_audio)} samples @ 24kHz)")

print("3. Extracting and quantizing Linear/Conv1d weights to INT8...")
model = pipeline.model
manifest = {"sample_rate": 24000, "layers": []}
bin_path = "output/weights_int8.bin"

total_params = 0
with open(bin_path, "wb") as f_bin:
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            w = module.weight.detach().cpu().numpy().astype(np.float32)
            max_abs = float(np.max(np.abs(w)))
            scale = max_abs / 127.0 if max_abs > 0 else 1.0
            w_int8 = np.clip(np.round(w / scale), -127, 127).astype(np.int8)

            offset = f_bin.tell()
            raw_bytes = w_int8.tobytes()
            f_bin.write(raw_bytes)

            manifest["layers"].append({
                "name": name,
                "type": module.__class__.__name__,
                "shape": list(w.shape),
                "scale": scale,
                "offset": offset,
                "nbytes": len(raw_bytes),
            })
            total_params += w.size

with open("output/manifest.json", "w") as f_man:
    json.dump(manifest, f_man, indent=2)

print(f"   Extracted {len(manifest['layers'])} layers ({total_params:,} params)")
print(f"   Saved {bin_path} ({os.path.getsize(bin_path) / 1e6:.2f} MB) and output/manifest.json")
