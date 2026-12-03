// 8x8 INT8 MAC Array (64 PEs -> 64 DSP48E1 slices out of 220 on Zynq-7020)
// Computes an 8x8 output tile: C[i][j] += A[i][k] * B[k][j]
`timescale 1ns / 1ps

module mac_array_8x8 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_acc,
    input  wire        en,
    // 8 activation inputs (rows) packed as 8 x 8-bit = 64 bits
    input  wire [63:0] act_vec,
    // 8 weight inputs (cols) packed as 8 x 8-bit = 64 bits
    input  wire [63:0] wgt_vec,
    // 64 INT32 accumulator outputs packed as 64 x 32-bit = 2048 bits
    output wire [2047:0] acc_mat
);

    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : ROW
            wire signed [7:0] act_r = act_vec[r*8 +: 8];
            for (c = 0; c < 8; c = c + 1) begin : COL
                wire signed [7:0] wgt_c = wgt_vec[c*8 +: 8];
                wire signed [31:0] pe_acc;

                mac_pe u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .clear_acc (clear_acc),
                    .en        (en),
                    .act_in    (act_r),
                    .wgt_in    (wgt_c),
                    .acc_out   (pe_acc)
                );

                assign acc_mat[(r*8 + c)*32 +: 32] = pe_acc;
            end
        end
    endgenerate

endmodule
