// Single INT8 x INT8 -> INT32 Multiply-Accumulate Processing Element
// Maps cleanly to a single Xilinx DSP48E1 slice on Zynq-7020 (PYNQ-Z1)
`timescale 1ns / 1ps

module mac_pe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_acc,
    input  wire        en,
    input  wire signed [7:0]  act_in,
    input  wire signed [7:0]  wgt_in,
    output reg  signed [31:0] acc_out
);

    wire signed [15:0] prod;
    assign prod = act_in * wgt_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 32'sd0;
        end else if (clear_acc) begin
            acc_out <= 32'sd0;
        end else if (en) begin
            acc_out <= acc_out + {{16{prod[15]}}, prod};
        end
    end

endmodule
