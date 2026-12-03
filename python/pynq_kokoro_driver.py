"""
PYNQ-Z1 Real FPGA Driver for Kokoro-82M TTS (16x12 INT4+Sparse / 8x8 INT8).
Copy kokoro.bit, kokoro.hwh, weights_int4_sparse.bin, and manifest.json to PYNQ-Z1.
"""
import json
import numpy as np
from pynq import Overlay, allocate

ol = Overlay("kokoro.bit")
dma = ol.axi_dma_0
accel = ol.kokoro_accel_top_0

with open("manifest.json") as f:
    manifest = json.load(f)

act_buf = allocate(shape=(8, 64), dtype=np.int8)
out_buf = allocate(shape=(8, 8), dtype=np.int8)


def run_kokoro_tile(act_i8: np.ndarray, k_len: int = 64, shift: int = 10) -> np.ndarray:
    np.copyto(act_buf[:act_i8.shape[0], :k_len], act_i8)
    accel.write(0x10, k_len)
    accel.write(0x14, 0)
    accel.write(0x18, 1)
    accel.write(0x1C, shift)
    accel.write(0x00, 1)
    dma.sendchannel.transfer(act_buf)
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()
    return out_buf.copy()


if __name__ == "__main__":
    print(f"PYNQ-Z1 Kokoro TTS Driver ready: {len(manifest['layers'])} layers loaded.")
