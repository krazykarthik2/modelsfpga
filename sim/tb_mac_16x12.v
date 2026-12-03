// Testbench for 16x12 INT4 Sparse MAC Array (mac_array_16x12.v)
`timescale 1ns / 1ps

module tb_mac_16x12;

    reg          clk;
    reg          rst_n;
    reg          clear_acc;
    reg          en;
    reg  [127:0] act_vec;
    reg  [47:0]  wgt_vec;
    wire [6143:0] acc_mat;

    mac_array_16x12 dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear_acc (clear_acc),
        .en        (en),
        .act_vec   (act_vec),
        .wgt_vec   (wgt_vec),
        .acc_mat   (acc_mat)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer k, r, c;
    reg signed [7:0]  a_val;
    reg signed [3:0]  w_val;
    reg signed [31:0] got, expected;
    integer mismatches;

    initial begin
        rst_n     = 0;
        clear_acc = 1;
        en        = 0;
        act_vec   = 128'd0;
        wgt_vec   = 48'd0;
        mismatches = 0;

        #20;
        rst_n     = 1;
        clear_acc = 0;

        // Run K=32 cycles with deterministic INT8 activations & INT4 sparse weights
        for (k = 0; k < 32; k = k + 1) begin
            @(negedge clk);
            en = 1;
            for (r = 0; r < 16; r = r + 1) begin
                a_val = (r + k) - 16;
                act_vec[r*8 +: 8] = a_val;
            end
            for (c = 0; c < 12; c = c + 1) begin
                // 2:4-like sparsity: every odd (c+k)%2 == 0 is 0
                w_val = ((c + k) % 2 == 0) ? 4'sd0 : (((c % 5) + 1));
                wgt_vec[c*4 +: 4] = w_val;
            end
        end

        @(negedge clk);
        en = 0;
        #10;

        // Verify all 192 PE accumulators
        for (r = 0; r < 16; r = r + 1) begin
            for (c = 0; c < 12; c = c + 1) begin
                expected = 0;
                for (k = 0; k < 32; k = k + 1) begin
                    a_val = (r + k) - 16;
                    w_val = ((c + k) % 2 == 0) ? 4'sd0 : (((c % 5) + 1));
                    expected = expected + (a_val * w_val);
                end
                got = $signed(acc_mat[(r*12 + c)*32 +: 32]);
                if (got !== expected) begin
                    mismatches = mismatches + 1;
                end
            end
        end

        $display("16x12 INT4 Sparse RTL Sim: %0d / 192 mismatches", mismatches);
        $finish;
    end

endmodule
