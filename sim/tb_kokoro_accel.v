// Testbench for kokoro_accel_top
// Reads K-length 8-wide INT8 activation & weight vectors from sim/tile_in.hex,
// runs the 8x8 MAC + requantization pipeline, and writes 8x8 INT8 results to sim/tile_out.hex.
`timescale 1ns / 1ps

module tb_kokoro_accel;

    reg         clk;
    reg         rst_n;
    reg         start;
    reg  [15:0] k_len;
    reg  [1:0]  act_mode;
    reg  signed [15:0] quant_mult;
    reg  [4:0]  quant_shift;
    wire        done;

    reg         in_valid;
    reg  [63:0] act_vec;
    reg  [63:0] wgt_vec;
    wire        out_valid;
    wire [63:0] out_vec;

    kokoro_accel_top dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (start),
        .k_len       (k_len),
        .act_mode    (act_mode),
        .quant_mult  (quant_mult),
        .quant_shift (quant_shift),
        .done        (done),
        .in_valid    (in_valid),
        .act_vec     (act_vec),
        .wgt_vec     (wgt_vec),
        .out_valid   (out_valid),
        .out_vec     (out_vec)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    // Max K * N_TILES = 8,388,608 for large batched tile testbench
    reg [63:0] act_mem [0:8388607];
    reg [63:0] wgt_mem [0:8388607];
    integer fd_out;
    integer i, t, r_idx;
    integer k_val, n_tiles, shift_val, full_prec;
    reg [8*256-1:0] act_path, wgt_path, out_path;

    initial begin
        if (!$value$plusargs("K=%d", k_val)) k_val = 16;
        if (!$value$plusargs("N_TILES=%d", n_tiles)) n_tiles = 1;
        if (!$value$plusargs("SHIFT=%d", shift_val)) shift_val = 7;
        if (!$value$plusargs("FULL_PREC=%d", full_prec)) full_prec = 0;
        if (!$value$plusargs("ACT=%s", act_path)) act_path = "sim/act_in.hex";
        if (!$value$plusargs("WGT=%s", wgt_path)) wgt_path = "sim/wgt_in.hex";
        if (!$value$plusargs("OUT=%s", out_path)) out_path = "sim/tile_out.hex";
        $readmemh(act_path, act_mem);
        $readmemh(wgt_path, wgt_mem);
        fd_out = $fopen(out_path, "w");

        rst_n       = 0;
        start       = 0;
        in_valid    = 0;
        act_vec     = 64'd0;
        wgt_vec     = 64'd0;
        k_len       = k_val[15:0];
        act_mode    = 2'd0;
        quant_mult  = 16'sd1;
        quant_shift = shift_val[4:0];

        #20;
        rst_n = 1;
        #10;

        for (t = 0; t < n_tiles; t = t + 1) begin
            @(negedge clk);
            start = 1;
            @(negedge clk);
            start = 0;

            for (i = 0; i < k_val; i = i + 1) begin
                @(negedge clk);
                in_valid = 1;
                act_vec  = act_mem[t * k_val + i];
                wgt_vec  = wgt_mem[t * k_val + i];
            end

            @(negedge clk);
            in_valid = 0;

            wait (done == 1'b1);
            if (full_prec) begin
                for (r_idx = 0; r_idx < 8; r_idx = r_idx + 1) begin
                    $fwrite(fd_out, "%064h\n", dut.acc_mat[r_idx*256 +: 256]);
                end
            end
            #20;
        end

        #20;
        $fclose(fd_out);
        $display("RTL_SIM_DONE K=%0d N_TILES=%0d", k_val, n_tiles);
        $finish;
    end

    always @(posedge clk) begin
        if (out_valid && !full_prec) begin
            $fwrite(fd_out, "%016h\n", out_vec);
        end
    end

endmodule
