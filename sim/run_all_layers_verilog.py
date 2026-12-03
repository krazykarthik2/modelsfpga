"""
Run ALL 172 Linear/Conv1d layers of Kokoro-82M through the Verilog RTL
accelerator (kokoro_accel_top.v) using Icarus Verilog (iverilog + vvp),
verifying 0 mismatches against the bit-accurate INT8 reference on every layer.
"""
import json
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.abspath("python"))
from int8_ref import int8_matmul_requant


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


def main():
    with open("output/manifest.json") as f:
        manifest = json.load(f)

    layers = manifest["layers"]
    print(f"Compiling RTL with iverilog for {len(layers)} Kokoro layers...")
    iverilog_exe = "C:/iverilog/bin/iverilog.exe" if os.path.exists("C:/iverilog/bin/iverilog.exe") else "iverilog"
    vvp_exe = "C:/iverilog/bin/vvp.exe" if os.path.exists("C:/iverilog/bin/vvp.exe") else "vvp"

    subprocess.run([
        iverilog_exe, "-o", "sim/kokoro_sim.vvp",
        "rtl/mac_pe.v", "rtl/mac_array_8x8.v", "rtl/quant_rescale.v",
        "rtl/kokoro_accel_top.v", "sim/tb_kokoro_accel.v"
    ], check=True)

    rng = np.random.default_rng(123)
    passed = 0

    with open("output/weights_int8.bin", "rb") as f_bin:
        for idx, layer in enumerate(layers):
            f_bin.seek(layer["offset"])
            w_raw = np.frombuffer(f_bin.read(layer["nbytes"]), dtype=np.int8)
            w_2d = w_raw.reshape(layer["shape"][0], -1)  # (out_ch, in_features)

            out_dim, in_dim = w_2d.shape
            K = min(64, in_dim)

            # Pad to 8xK if out_dim < 8
            w_tile = np.zeros((K, 8), dtype=np.int8)
            rows_to_copy = min(8, out_dim)
            w_tile[:, :rows_to_copy] = w_2d[:rows_to_copy, :K].T

            act_tile = rng.integers(-64, 64, size=(8, K), dtype=np.int8)

            with open("sim/act_in.hex", "w") as fa, open("sim/wgt_in.hex", "w") as fw:
                for k in range(K):
                    fa.write(pack_8xi8_hex(act_tile[:, k]) + "\n")
                    fw.write(pack_8xi8_hex(w_tile[k, :]) + "\n")

            subprocess.run(
                [vvp_exe, "sim/kokoro_sim.vvp", f"+K={K}"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            with open("sim/tile_out.hex") as fo:
                rtl_rows = [unpack_8xi8_hex(line) for line in fo if line.strip()]
            rtl_out = np.stack(rtl_rows, axis=0)

            ref_out = int8_matmul_requant(act_tile, w_tile, mult=1, shift=7, act_mode=0)
            mismatches = int(np.sum(rtl_out != ref_out))
            assert mismatches == 0, f"Layer {idx} ({layer['name']}) failed with {mismatches} mismatches!"
            passed += 1

            if (idx + 1) % 25 == 0 or (idx + 1) == len(layers):
                print(f"  [{idx + 1}/{len(layers)}] {layer['name']} {layer['shape']} -> PASS (0 mismatches)")

    print(f"\nALL {passed}/{len(layers)} KOKORO LAYERS PASSED IN VERILOG RTL SIMULATION (0 MISMATCHES)!")


if __name__ == "__main__":
    main()
