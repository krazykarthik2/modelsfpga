"""
Convert tiiuae/Falcon-E-3B-Instruct ternary weights to Hummingbird VPU format
and simulate in Verilog (iverilog + vvp), verifying 0 mismatches.
"""
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import subprocess
import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODEL_ID = "tiiuae/Falcon-E-3B-Instruct"

print(f"1. Loading {MODEL_ID} to extract real ternary weights...")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True)

# Find first BitLinear / Linear layer in layer 0
target_name, target_mod = next(
    (n, m) for n, m in model.named_modules()
    if "layers.0" in n and hasattr(m, "weight") and m.weight.ndim == 2 and m.weight.shape[0] >= 16
)
w_fp = target_mod.weight.detach().cpu().numpy()[:16, :32]  # 16 lanes x 32 (8 steps of 4)
# Ternarize to {-1, 0, +1}
thresh = 0.5 * np.mean(np.abs(w_fp))
w_tern = np.where(w_fp > thresh, 1, np.where(w_fp < -thresh, -1, 0)).astype(np.int8)
print(f"   Extracted {target_name} tile (16x32), sparsity: {100.0 * np.mean(w_tern == 0):.1f}% zeros")

rng = np.random.default_rng(7)
act_int8 = rng.integers(-32, 32, size=(8, 4), dtype=np.int8)

# Generate Verilog testbench stimulus for real Falcon-E-3B ternary weights
with open("sim_llm/tb_falcon_vpu.v", "w") as f:
    f.write("`timescale 1ns / 1ps\nmodule tb_falcon_vpu;\n")
    f.write("  reg clk=0, rst_n=0, clear_acc=1, en=0, mode=0;\n")
    f.write("  reg [31:0] act_dot_vec=0; reg signed [7:0] act_axpy_scalar=0;\n")
    f.write("  reg [255:0] wgt_mat=0; wire [511:0] dot_out_vec;\n")
    f.write("  hummingbird_vpu dut(clk,rst_n,clear_acc,en,mode,act_dot_vec,act_axpy_scalar,wgt_mat,dot_out_vec);\n")
    f.write("  always #5 clk = ~clk;\n  integer fd;\n  initial begin\n    #20; rst_n=1; clear_acc=0;\n")
    for step in range(8):
        a_hex = "".join(f"{int(act_int8[step, k]) & 0xFF:02x}" for k in reversed(range(4)))
        w_nibbles = []
        for l in reversed(range(16)):
            for k in reversed(range(4)):
                w_nibbles.append(f"{int(w_tern[l, step*4 + k]) & 0xF:x}")
        w_hex = "".join(w_nibbles)
        f.write(f"    @(negedge clk); en=1; act_dot_vec=32'h{a_hex}; wgt_mat=256'h{w_hex};\n")
    f.write("    @(negedge clk); en=0; #10;\n")
    f.write("    fd=$fopen(\"sim_llm/falcon_out.hex\",\"w\"); $fwrite(fd,\"%0128h\\n\",dot_out_vec); $fclose(fd);\n")
    f.write("    $display(\"FALCON_FPGA_SIM_DONE\"); $finish;\n  end\nendmodule\n")

print("2. Compiling & simulating Hummingbird VPU with real Falcon-E-3B ternary weights...")
subprocess.run([
    "C:/iverilog/bin/iverilog.exe", "-o", "sim_llm/falcon_vpu.vvp",
    "rtl_llm/gemv_pe_dot_axpy.v", "rtl_llm/hummingbird_vpu.v", "sim_llm/tb_falcon_vpu.v"
], check=True)
subprocess.run(["C:/iverilog/bin/vvp.exe", "sim_llm/falcon_vpu.vvp"], check=True)

with open("sim_llm/falcon_out.hex") as f:
    val = int(f.read().strip(), 16)
rtl_out = np.array([
    np.int32((val >> (l * 32)) & 0xFFFFFFFF if ((val >> (l * 32)) & 0xFFFFFFFF) < 0x80000000
             else ((val >> (l * 32)) & 0xFFFFFFFF) - 0x100000000)
    for l in range(16)
], dtype=np.int32)

ref_out = (w_tern.astype(np.int32) @ act_int8.reshape(-1).astype(np.int32))
mismatches = int(np.sum(rtl_out != ref_out))
print(f"3. Falcon-E-3B Ternary FPGA RTL vs Reference: {mismatches} / 16 lane mismatches!")
assert mismatches == 0
