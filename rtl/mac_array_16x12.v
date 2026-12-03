// 16x12 INT4 Sparse MAC Array (192 DSP48E1 slices out of 220 on Zynq-7020)
// 3x compute throughput vs 8x8 array; packed INT4 weights cut DDR3 bandwidth 2x.
`timescale 1ns / 1ps

module mac_array_16x12 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_acc,
    input  wire        en,
    input  wire [127:0] act_vec, // 16 x INT8 activations
    input  wire [47:0]  wgt_vec, // 12 x INT4 weights (6 bytes!)
    output wire [6143:0] acc_mat // 16*12 = 192 x INT32 accumulators
);

    genvar r, c;
    generate
        for (r = 0; r < 16; r = r + 1) begin : ROW
            wire signed [7:0] act_r = act_vec[r*8 +: 8];
            for (c = 0; c < 12; c = c + 1) begin : COL
                wire signed [3:0] wgt_c = wgt_vec[c*4 +: 4];
                wire signed [31:0] pe_acc;

                mac_pe_int4 u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .clear_acc (clear_acc),
                    .en        (en),
                    .act_in    (act_r),
                    .wgt_in    (wgt_c),
                    .acc_out   (pe_acc)
                );

                assign acc_mat[(r*12 + c)*32 +: 32] = pe_acc;
            end
        end
    endgenerate

endmodule
