// INT32 -> INT8 Requantization + Optional LeakyReLU / ReLU Unit
// Computes: val = (acc_in * mult) >>> shift
// Applies ReLU (act_mode=1) or LeakyReLU alpha=0.125 (act_mode=2), then saturates to [-128, 127].
`timescale 1ns / 1ps

module quant_rescale (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire signed [31:0] acc_in,
    input  wire signed [31:0] bias_in,
    input  wire signed [15:0] mult_in,
    input  wire [4:0]  shift_in,
    input  wire [1:0]  act_mode, // 0: linear, 1: ReLU, 2: LeakyReLU (1/8)
    output reg         valid_out,
    output reg  signed [7:0]  q_out
);

    wire signed [31:0] biased = acc_in + bias_in;
    wire signed [31:0] act_val =
        (act_mode == 2'd1 && biased < 0) ? 32'sd0 :
        (act_mode == 2'd2 && biased < 0) ? (biased >>> 3) :
        biased;

    wire signed [47:0] scaled = act_val * mult_in;
    wire signed [47:0] shifted = scaled >>> shift_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            q_out     <= 8'sd0;
        end else begin
            valid_out <= valid_in;
            if (shifted > 48'sd127)
                q_out <= 8'sd127;
            else if (shifted < -48'sd128)
                q_out <= -8'sd128;
            else
                q_out <= shifted[7:0];
        end
    end

endmodule
