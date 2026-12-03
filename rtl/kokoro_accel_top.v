// Top-Level Kokoro TTS INT8 Accelerator for PYNQ-Z1 (Zynq-7020, 53.2k LUTs)
// Streams 8-wide INT8 activations & weights into an 8x8 MAC array,
// accumulates K steps, then requantizes and streams out 8-wide INT8 results.
`timescale 1ns / 1ps

module kokoro_accel_top (
    input  wire        clk,
    input  wire        rst_n,

    // Control interface (maps to AXI4-Lite slave in Vivado)
    input  wire        start,
    input  wire [15:0] k_len,      // Inner dimension K
    input  wire [1:0]  act_mode,   // 0: linear, 1: ReLU, 2: LeakyReLU
    input  wire signed [15:0] quant_mult,
    input  wire [4:0]  quant_shift,
    output reg         done,

    // Streaming inputs (maps to AXI4-Stream slaves)
    input  wire        in_valid,
    input  wire [63:0] act_vec,    // 8 x INT8 activations
    input  wire [63:0] wgt_vec,    // 8 x INT8 weights

    // Streaming output (maps to AXI4-Stream master)
    output wire        out_valid,
    output wire [63:0] out_vec     // 8 x INT8 outputs (row-by-row readout)
);

    localparam S_IDLE   = 2'd0;
    localparam S_MAC    = 2'd1;
    localparam S_DRAIN  = 2'd2;
    localparam S_DONE   = 2'd3;

    reg [1:0]  state;
    reg [15:0] k_cnt;
    reg [2:0]  drain_row;
    wire       clear_acc = (state == S_IDLE) && start;
    wire       mac_en    = (state == S_MAC) && in_valid;

    wire [2047:0] acc_mat;

    mac_array_8x8 u_array (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear_acc (clear_acc),
        .en        (mac_en),
        .act_vec   (act_vec),
        .wgt_vec   (wgt_vec),
        .acc_mat   (acc_mat)
    );

    // 8 parallel requantization units for draining 1 row (8 columns) per cycle
    wire [7:0]  q_valid;
    wire [63:0] q_row_out;
    wire        drain_valid = (state == S_DRAIN);

    genvar c;
    generate
        for (c = 0; c < 8; c = c + 1) begin : Q_COL
            wire signed [31:0] acc_cell = acc_mat[(drain_row*8 + c)*32 +: 32];
            quant_rescale u_quant (
                .clk       (clk),
                .rst_n     (rst_n),
                .valid_in  (drain_valid),
                .acc_in    (acc_cell),
                .bias_in   (32'sd0),
                .mult_in   (quant_mult),
                .shift_in  (quant_shift),
                .act_mode  (act_mode),
                .valid_out (q_valid[c]),
                .q_out     (q_row_out[c*8 +: 8])
            );
        end
    endgenerate

    assign out_valid = q_valid[0];
    assign out_vec   = q_row_out;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            k_cnt       <= 16'd0;
            drain_row   <= 3'd0;
            done        <= 1'b0;
        end else begin
            done        <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        k_cnt <= 16'd0;
                        state <= S_MAC;
                    end
                end

                S_MAC: begin
                    if (in_valid) begin
                        if (k_cnt == k_len - 16'd1) begin
                            drain_row <= 3'd0;
                            state     <= S_DRAIN;
                        end else begin
                            k_cnt <= k_cnt + 16'd1;
                        end
                    end
                end

                S_DRAIN: begin
                    if (drain_row == 3'd7) begin
                        state <= S_DONE;
                    end else begin
                        drain_row <= drain_row + 3'd1;
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
            endcase
        end
    end

endmodule
