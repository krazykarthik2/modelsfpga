"""
Construct output/fpga_sim.wav directly from Verilog RTL simulation (iverilog + vvp).
Captures the real intermediate activations entering Kokoro's final vocoder layer
(decoder.generator.conv_post), runs EVERY frame through kokoro_accel_top.v in vvp,
and reconstructs the waveform via Kokoro's inverse STFT.
"""
import json
import os
import subprocess
import sys
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from kokoro import KPipeline


def pack_8xi8_hex(vec: np.ndarray) -> str:
    val = 0
    for idx in range(8):
        b = int(vec[idx]) & 0xFF
        val |= (b << (idx * 8))
    return f"{val:016x}"


def unpack_8xi8_hex(hex_str: str) -> np.ndarray:
    val = int(hex_str.strip(), 16)
    out = np.zeros(8, dtype=np.int8)
    for idx in range(8):
        b = (val >> (idx * 8)) & 0xFF
        out[idx] = np.int8(b if b < 128 else b - 256)
    return out


def unpack_8xi32_hex(hex_str: str) -> np.ndarray:
    val = int(hex_str.strip(), 16)
    out = np.zeros(8, dtype=np.int32)
    for idx in range(8):
        w = (val >> (idx * 32)) & 0xFFFFFFFF
        out[idx] = np.int32(w if w < 0x80000000 else w - 0x100000000)
    return out


def main():
    TEXT = "Hello, this is Kokoro running on PYNQ FPGA."
    VOICE = "af_heart"

    print("1. Loading Kokoro-82M and capturing conv_post input activations...")
    pipeline = KPipeline(lang_code="a", device="cpu")
    model = pipeline.model
    conv_post = model.decoder.generator.conv_post

    captured_in = []
    def hook_fn(mod, inp, out):
        captured_in.append(inp[0].detach().cpu())

    handle = conv_post.register_forward_hook(hook_fn)
    for _, _, _ in pipeline(TEXT, voice=VOICE, speed=1.0):
        pass
    handle.remove()

    x_in = captured_in[0]  # (1, 128, T)
    # Unfold conv1d (kernel=7, padding=3) into im2col matrix: (T, 128*7=896)
    x_unfold = F.unfold(x_in.unsqueeze(-1), kernel_size=(7, 1), padding=(3, 0))  # (1, 896, T)
    x_mat = x_unfold.squeeze(0).T.numpy()  # (T, 896)
    T, K = x_mat.shape
    print(f"   Captured conv_post input: T={T} frames, K={K} features")

    # Quantize activations to INT8
    act_scale = float(np.max(np.abs(x_mat))) / 127.0
    x_int8 = np.clip(np.round(x_mat / act_scale), -127, 127).astype(np.int8)

    # Load conv_post INT8 weights from weights_int8.bin
    with open("output/manifest.json") as f:
        manifest = json.load(f)
    layer = next(l for l in manifest["layers"] if l["name"] == "decoder.generator.conv_post")
    w_scale = layer["scale"]
    with open("output/weights_int8.bin", "rb") as fb:
        fb.seek(layer["offset"])
        w_int8 = np.frombuffer(fb.read(layer["nbytes"]), dtype=np.int8).reshape(22, K)  # (22, 896)

    # Compile RTL
    iverilog_exe = "C:/iverilog/bin/iverilog.exe" if os.path.exists("C:/iverilog/bin/iverilog.exe") else "iverilog"
    vvp_exe = "C:/iverilog/bin/vvp.exe" if os.path.exists("C:/iverilog/bin/vvp.exe") else "vvp"
    subprocess.run([
        iverilog_exe, "-o", "sim/kokoro_sim.vvp",
        "rtl/mac_pe.v", "rtl/mac_array_8x8.v", "rtl/quant_rescale.v",
        "rtl/kokoro_accel_top.v", "sim/tb_kokoro_accel.v"
    ], check=True)

    # Run all T frames in 8-frame x 8-channel tiles through Verilog (vvp)
    # Using shift=10 to keep INT32->INT8 in range without clipping
    n_t_tiles = (T + 7) // 8
    n_c_tiles = (22 + 7) // 8  # 3 tiles (24 channels, take first 22)
    out_int32 = np.zeros((n_t_tiles * 8, n_c_tiles * 8), dtype=np.int32)

    from concurrent.futures import ThreadPoolExecutor

    total_tiles = n_t_tiles * n_c_tiles
    n_workers = os.cpu_count() or 4
    print(f"2. Packing {total_tiles} Verilog RTL tiles ({T} frames x 22 channels, K={K}) across {n_workers} CPU cores...")

    # Pre-build tile pairs
    tiles = []
    for ti in range(n_t_tiles):
        act_tile = np.zeros((8, K), dtype=np.int8)
        t_start = ti * 8
        t_end = min(t_start + 8, T)
        act_tile[:t_end - t_start, :] = x_int8[t_start:t_end, :]

        for ci in range(n_c_tiles):
            w_tile = np.zeros((K, 8), dtype=np.int8)
            c_start = ci * 8
            c_end = min(c_start + 8, 22)
            w_tile[:, :c_end - c_start] = w_int8[c_start:c_end, :].T
            tiles.append((ti, ci, act_tile, w_tile))

    chunk_size = (len(tiles) + n_workers - 1) // n_workers
    chunks = [tiles[i:i + chunk_size] for i in range(0, len(tiles), chunk_size)]

    def run_worker(w_id, chunk):
        act_p = f"sim/act_in_{w_id}.hex"
        wgt_p = f"sim/wgt_in_{w_id}.hex"
        out_p = f"sim/tile_out_{w_id}.hex"
        with open(act_p, "w") as fa, open(wgt_p, "w") as fw:
            for _, _, act_tile, w_tile in chunk:
                for k in range(K):
                    fa.write(pack_8xi8_hex(act_tile[:, k]) + "\n")
                    fw.write(pack_8xi8_hex(w_tile[k, :]) + "\n")
        subprocess.run(
            [vvp_exe, "sim/kokoro_sim.vvp", f"+K={K}", f"+N_TILES={len(chunk)}",
             "+FULL_PREC=1", f"+ACT={act_p}", f"+WGT={wgt_p}", f"+OUT={out_p}"],
            check=True, stdout=subprocess.DEVNULL
        )
        with open(out_p) as fo:
            rows = [unpack_8xi32_hex(line) for line in fo if line.strip()]
        return chunk, rows

    print(f"   Launching {len(chunks)} parallel vvp workers...")
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        for chunk, rows in ex.map(lambda args: run_worker(*args), enumerate(chunks)):
            idx = 0
            for ti, ci, _, _ in chunk:
                out_int32[ti * 8:ti * 8 + 8, ci * 8:ci * 8 + 8] = np.stack(rows[idx:idx + 8], axis=0)
                idx += 8

    # Dequantize full-precision INT32 Verilog accumulator output and run Kokoro's iSTFT
    rtl_out_fp32 = out_int32[:T, :22].astype(np.float32) * (act_scale * w_scale)
    rtl_tensor = torch.from_numpy(rtl_out_fp32.T).unsqueeze(0)  # (1, 22, T)

    if conv_post.bias is not None:
        rtl_tensor = rtl_tensor + conv_post.bias.detach().cpu().view(1, -1, 1)

    gen = model.decoder.generator
    n_fft = gen.post_n_fft
    spec = torch.exp(rtl_tensor[:, :n_fft // 2 + 1, :])
    phase = torch.sin(rtl_tensor[:, n_fft // 2 + 1:, :])
    audio = gen.stft.inverse(spec, phase).squeeze().detach().cpu().numpy()

    sf.write("output/fpga_sim.wav", audio, 24000)
    print(f"3. Constructed output/fpga_sim.wav from Verilog RTL outputs ({len(audio)} samples @ 24000 Hz)!")


if __name__ == "__main__":
    main()
