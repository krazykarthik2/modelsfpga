# Kokoro-82M TTS on PYNQ-Z1 (Zynq-7020, 53.2k LUTs) — Deployment Instructions

## 1. Hardware Resource Budget (XC7Z020-1CLG400C)
| Resource | Available | Used (8×8 INT8 Array) | Utilization |
| :--- | :--- | :--- | :--- |
| **LUTs** | 53,200 | ~16,000–22,000 | ~35% |
| **DSP48E1** | 220 | 64 (8×8 MAC) + 8 (Requant) = 72 | ~33% |
| **BRAM (36Kb)** | 140 (630 KB) | ~32 (Tile Buffers) | ~23% |
| **DDR3** | 512 MB | ~82 MB (`weights_int8.bin`) | ~16% |

---

## 2. Vivado Block Design (PYNQ-Z1)
1. Create a new Vivado project targeting **xc7z020clg400-1** (PYNQ-Z1).
2. Add the RTL files from `rtl/`:
   - `mac_pe.v`
   - `mac_array_8x8.v`
   - `quant_rescale.v`
   - `kokoro_accel_top.v`
3. Package `kokoro_accel_top` as a Vivado IP (or wrap it with AXI4-Lite for `start`/`k_len`/`act_mode`/`quant_mult`/`quant_shift`/`done` and AXI4-Stream for `act_vec`/`wgt_vec`/`out_vec`).
4. In the Block Design:
   - Add **ZYNQ7 Processing System** (`processing_system7_0`), run **Block Automation** for PYNQ-Z1, and enable **HP0** (64-bit) + **GP0** (32-bit).
   - Add **AXI Direct Memory Access** (`axi_dma_0`) connected to `S_AXI_HP0` via **AXI SmartConnect**.
   - Connect `axi_dma_0` `M_AXIS_MM2S` → `kokoro_accel_top` input stream, and `kokoro_accel_top` output stream → `axi_dma_0` `S_AXIS_S2MM`.
5. Generate Bitstream → export `kokoro.bit` and `kokoro.hwh`.

---

## 3. Running on PYNQ-Z1 (ARM Cortex-A9 + PL)
Copy `kokoro.bit`, `kokoro.hwh`, `output/weights_int8.bin`, and `output/manifest.json` to your PYNQ-Z1 Jupyter workspace, then run:

```python
import json
import numpy as np
from pynq import Overlay, allocate

ol = Overlay("kokoro.bit")
dma = ol.axi_dma_0
accel = ol.kokoro_accel_top_0

with open("manifest.json") as f:
    manifest = json.load(f)

# Allocate contiguous DDR3 buffer for weights & activations
w_buf = allocate(shape=(8, 64), dtype=np.int8)
out_buf = allocate(shape=(8, 8), dtype=np.int8)

# Configure accelerator registers (AXI4-Lite)
accel.write(0x10, 64)   # k_len = 64
accel.write(0x14, 0)    # act_mode = 0 (linear)
accel.write(0x18, 1)    # quant_mult = 1
accel.write(0x1C, 7)    # quant_shift = 7
accel.write(0x00, 1)    # start = 1

# Stream via AXI DMA
dma.sendchannel.transfer(w_buf)
dma.recvchannel.transfer(out_buf)
dma.sendchannel.wait()
dma.recvchannel.wait()
```
