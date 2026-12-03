"""
PYNQ-Z1 Real FPGA Driver for tiiuae/Falcon-E-3B-Instruct (Hummingbird VPU)
Copy falcon.bit, falcon.hwh, falcon_ternary.bin, falcon_embed_fp16.bin,
and falcon_manifest.json to your PYNQ-Z1 board and run this script.
"""
import json
import numpy as np
from pynq import Overlay, allocate

ol = Overlay("falcon.bit")
dma = ol.axi_dma_0
vpu = ol.hummingbird_vpu_0

with open("falcon_manifest.json") as f:
    manifest = json.load(f)

# Pre-allocate contiguous DDR3 buffers for column-aligned AXI4-HP burst transfers
act_buf = allocate(shape=(64,), dtype=np.int8)
wgt_buf = allocate(shape=(16, 64), dtype=np.uint8)
out_buf = allocate(shape=(16,), dtype=np.int32)


def run_vpu_tile(act_i8: np.ndarray, wgt_packed: np.ndarray) -> np.ndarray:
    np.copyto(act_buf[:len(act_i8)], act_i8)
    np.copyto(wgt_buf.reshape(-1)[:len(wgt_packed)], wgt_packed)
    vpu.write(0x00, 1)  # start
    dma.sendchannel.transfer(wgt_buf)
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()
    return out_buf.copy()


if __name__ == "__main__":
    print(f"PYNQ-Z1 Hummingbird Driver ready: {len(manifest['layers'])} layers loaded.")
