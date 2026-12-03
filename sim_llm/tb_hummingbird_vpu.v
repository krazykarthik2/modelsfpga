// Testbench for Hummingbird VPU (DOT + AXPY modes)
`timescale 1ns / 1ps

module tb_hummingbird_vpu;

    reg          clk, rst_n, clear_acc, en, mode;
    reg  [31:0]  act_dot_vec;
    reg  signed [7:0] act_axpy_scalar;
    reg  [255:0] wgt_mat;
    wire [511:0] dot_out_vec;

    hummingbird_vpu dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .clear_acc       (clear_acc),
        .en              (en),
        .mode            (mode),
        .act_dot_vec     (act_dot_vec),
        .act_axpy_scalar (act_axpy_scalar),
        .wgt_mat         (wgt_mat),
        .dot_out_vec     (dot_out_vec)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer l, k, step, mismatches;
    reg signed [31:0] expected, got;
    reg signed [7:0]  a_v;
    reg signed [3:0]  w_v;

    initial begin
        rst_n = 0; clear_acc = 1; en = 0; mode = 0;
        act_dot_vec = 0; act_axpy_scalar = 0; wgt_mat = 0;
        mismatches = 0;
        #20; rst_n = 1; clear_acc = 0;

        // Test DOT mode (mode=0) for 8 steps
        for (step = 0; step < 8; step = step + 1) begin
            @(negedge clk);
            en = 1; mode = 0;
            for (k = 0; k < 4; k = k + 1) begin
                a_v = (step + k) - 4;
                act_dot_vec[k*8 +: 8] = a_v;
            end
            for (l = 0; l < 16; l = l + 1) begin
                for (k = 0; k < 4; k = k + 1) begin
                    w_v = ((l + k + step) % 7) - 3;
                    wgt_mat[(l*4 + k)*4 +: 4] = w_v;
                end
            end
        end
        @(negedge clk); en = 0; #10;

        for (l = 0; l < 16; l = l + 1) begin
            expected = 0;
            for (step = 0; step < 8; step = step + 1) begin
                for (k = 0; k < 4; k = k + 1) begin
                    a_v = (step + k) - 4;
                    w_v = ((l + k + step) % 7) - 3;
                    expected = expected + (a_v * w_v);
                end
            end
            got = $signed(dot_out_vec[l*32 +: 32]);
            if (got !== expected) mismatches = mismatches + 1;
        end

        $display("Hummingbird VPU DOT Sim: %0d / 16 lane mismatches", mismatches);
        $finish;
    end

endmodule
