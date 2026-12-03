// Hummingbird Segmented DSP Chain + Reduction Tree VPU
// 4-element DSP sub-chains x 16 parallel lanes = 64 PEs (fits easily in 53k LUTs)
`timescale 1ns / 1ps

module hummingbird_vpu (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_acc,
    input  wire        en,
    input  wire        mode,          // 0: DOT, 1: AXPY
    input  wire [31:0] act_dot_vec,   // 4 x INT8 activations (shared across lanes)
    input  wire signed [7:0] act_axpy_scalar,
    input  wire [255:0] wgt_mat,      // 16 lanes x 4 INT4 weights = 64 x 4-bit
    output wire [511:0] dot_out_vec   // 16 x INT32 reduced outputs
);

    genvar l, k;
    generate
        for (l = 0; l < 16; l = l + 1) begin : LANE
            wire signed [31:0] sub_acc [0:3];
            for (k = 0; k < 4; k = k + 1) begin : CHAIN
                wire signed [7:0] a_dot = act_dot_vec[k*8 +: 8];
                wire signed [3:0] w_val = wgt_mat[(l*4 + k)*4 +: 4];

                gemv_pe_dot_axpy u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .clear_acc (clear_acc),
                    .en        (en),
                    .mode      (mode),
                    .act_dot   (a_dot),
                    .act_axpy  (act_axpy_scalar),
                    .wgt_in    (w_val),
                    .acc_out   (sub_acc[k])
                );
            end
            // 4-input reduction tree per lane
            wire signed [31:0] sum_01 = sub_acc[0] + sub_acc[1];
            wire signed [31:0] sum_23 = sub_acc[2] + sub_acc[3];
            assign dot_out_vec[l*32 +: 32] = sum_01 + sum_23;
        end
    endgenerate

endmodule
