"""
Pack Kokoro-82M INT8 weights into hardware-friendly INT4 + 2:4 structured sparsity
for the 16x12 Zynq-7020 MAC array (cuts DDR3 bandwidth by ~2x + 50% zero-skip).
"""
import json
import os
import numpy as np


def main():
    with open("output/manifest.json") as f:
        manifest = json.load(f)

    total_int8_bytes = os.path.getsize("output/weights_int8.bin")
    packed_chunks = []
    nonzero_count = 0
    total_count = 0

    with open("output/weights_int8.bin", "rb") as fb:
        for layer in manifest["layers"]:
            fb.seek(layer["offset"])
            w_i8 = np.frombuffer(fb.read(layer["nbytes"]), dtype=np.int8)

            # Quantize INT8 -> INT4 [-7, 7]
            w_i4 = np.clip(np.round(w_i8.astype(np.float32) / 16.0), -7, 7).astype(np.int8)

            # Apply 2:4 structured sparsity (keep top-2 magnitudes in every 4 weights)
            pad = (-len(w_i4)) % 4
            if pad:
                w_i4 = np.pad(w_i4, (0, pad))
            blocks = w_i4.reshape(-1, 4)
            idx_keep = np.argpartition(np.abs(blocks), 2, axis=1)[:, 2:]
            mask = np.zeros_like(blocks, dtype=bool)
            rows = np.arange(blocks.shape[0])[:, None]
            mask[rows, idx_keep] = True
            w_sparse = np.where(mask, blocks, 0).reshape(-1)

            nonzero_count += int(np.count_nonzero(w_sparse))
            total_count += len(w_sparse)

            # Pack 2 x INT4 nibbles per byte for contiguous AXI4-HP burst DMA
            w_u4 = (w_sparse & 0x0F).astype(np.uint8)
            packed = (w_u4[0::2] | (w_u4[1::2] << 4)).astype(np.uint8)
            packed_chunks.append(packed.tobytes())

    out_path = "output/weights_int4_sparse.bin"
    with open(out_path, "wb") as fout:
        for c in packed_chunks:
            fout.write(c)

    out_bytes = os.path.getsize(out_path)
    sparsity = 100.0 * (1.0 - nonzero_count / total_count)
    print(f"INT8 size:        {total_int8_bytes / 1e6:.2f} MB")
    print(f"INT4+Sparse size: {out_bytes / 1e6:.2f} MB ({total_int8_bytes / out_bytes:.2f}x DDR3 bandwidth reduction)")
    print(f"2:4 Sparsity:     {sparsity:.1f}% zeros (skipped in mac_pe_int4)")


if __name__ == "__main__":
    main()
