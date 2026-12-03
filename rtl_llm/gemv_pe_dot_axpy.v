// Hummingbird-style GEMV Processing Element supporting DOT and AXPY modes
// - mode=0 (DOT):  cascaded/accumulated dot-product (W * x, Q * K^T)
// - mode=1 (AXPY): in-place scalar * vector accumulation (S * V without V-transpose)
`timescale 1ns / 1ps

module gemv_pe_dot_axpy (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_acc,
    input  wire        en,
    input  wire        mode,       // 0: DOT, 1: AXPY
    input  wire signed [7:0]  act_dot,
    input  wire signed [7:0]  act_axpy,
    input  wire signed [3:0]  wgt_in,
    output reg  signed [31:0] acc_out
);

    wire signed [7:0]  act_sel = mode ? act_axpy : act_dot;
    wire signed [11:0] prod    = act_sel * wgt_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 32'sd0;
        end else if (clear_acc) begin
            acc_out <= 32'sd0;
        end else if (en && (wgt_in != 4'sd0)) begin
            acc_out <= acc_out + {{20{prod[11]}}, prod};
        end
    end

endmodule
