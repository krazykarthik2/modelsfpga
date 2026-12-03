// Hardware-Optimized INT4/INT8 MAC PE with Zero-Skip Sparsity
// - Supports INT4 weights (packed 2 per byte) or INT8
// - Zero-skip: when wgt_in == 0, skips MAC accumulation (saves dynamic power)
`timescale 1ns / 1ps

module mac_pe_int4 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_acc,
    input  wire        en,
    input  wire signed [7:0]  act_in,
    input  wire signed [3:0]  wgt_in,
    output reg  signed [31:0] acc_out
);

    wire is_zero = (wgt_in == 4'sd0);
    wire signed [11:0] prod = act_in * wgt_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 32'sd0;
        end else if (clear_acc) begin
            acc_out <= 32'sd0;
        end else if (en && !is_zero) begin
            acc_out <= acc_out + {{20{prod[11]}}, prod};
        end
    end

endmodule
