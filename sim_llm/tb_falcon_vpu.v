`timescale 1ns / 1ps
module tb_falcon_vpu;
  reg clk=0, rst_n=0, clear_acc=1, en=0, mode=0;
  reg [31:0] act_dot_vec=0; reg signed [7:0] act_axpy_scalar=0;
  reg [255:0] wgt_mat=0; wire [511:0] dot_out_vec;
  hummingbird_vpu dut(clk,rst_n,clear_acc,en,mode,act_dot_vec,act_axpy_scalar,wgt_mat,dot_out_vec);
  always #5 clk = ~clk;
  integer fd;
  initial begin
    #20; rst_n=1; clear_acc=0;
    @(negedge clk); en=1; act_dot_vec=32'h1c19f202; wgt_mat=256'h0000101011011111111010011110000100010011111111010111111111101111;
    @(negedge clk); en=1; act_dot_vec=32'h08e1f00a; wgt_mat=256'h0010111111110110010000101101101010111011110110010111110101001011;
    @(negedge clk); en=1; act_dot_vec=32'h0be9fa05; wgt_mat=256'h1101111111011011110110011111100110011111011101111111111101011011;
    @(negedge clk); en=1; act_dot_vec=32'h190b130f; wgt_mat=256'h1011111100100001110100110111101110111011111011101011110110011110;
    @(negedge clk); en=1; act_dot_vec=32'h05e21ef8; wgt_mat=256'h1111100011111111111011110110111110111001000100011100011101001111;
    @(negedge clk); en=1; act_dot_vec=32'h1104f5f7; wgt_mat=256'h1110011111111111111111110111111111111111111111111111111111111111;
    @(negedge clk); en=1; act_dot_vec=32'h15fae9f0; wgt_mat=256'h1011111110011111011110111110101111011000011011101111111111101111;
    @(negedge clk); en=1; act_dot_vec=32'hee09eb0a; wgt_mat=256'h1101111000010110111001001111100100011101011110011110111011101101;
    @(negedge clk); en=0; #10;
    fd=$fopen("sim_llm/falcon_out.hex","w"); $fwrite(fd,"%0128h\n",dot_out_vec); $fclose(fd);
    $display("FALCON_FPGA_SIM_DONE"); $finish;
  end
endmodule
