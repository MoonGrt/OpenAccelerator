// Inputs are intentionally sign-extended into the parameterized accumulator.
/* verilator lint_off WIDTH */
module ReduceEngine #(
  parameter integer DATA_WIDTH=8,
  parameter integer ACC_WIDTH=32,
  parameter integer ELEMENTS=4
) (
  input wire clk, input wire reset,
  input wire [1:0] mode,
  input wire input_valid, output wire input_ready,
  input wire signed [DATA_WIDTH-1:0] input_data,
  output wire output_valid, input wire output_ready,
  output wire signed [ACC_WIDTH-1:0] output_data
);
  localparam MEAN=1, MAXIMUM=2;
  integer count;
  reg full;
  reg signed [ACC_WIDTH-1:0] accumulator;
  assign input_ready = !full;
  assign output_valid = full;
  assign output_data = mode == MEAN ? accumulator / ELEMENTS : accumulator;
  always @(posedge clk) begin
    if (reset) begin count<=0; full<=0; accumulator<=0; end
    else begin
      if (full && output_ready) begin full<=0; count<=0; accumulator<=0; end
      else if (input_valid && input_ready) begin
        if (count == 0) accumulator <= input_data;
        else if (mode == MAXIMUM && input_data > accumulator) accumulator <= input_data;
        else if (mode != MAXIMUM) accumulator <= accumulator + input_data;
        if (count == ELEMENTS-1) full <= 1; else count <= count + 1;
      end
    end
  end
endmodule
/* verilator lint_on WIDTH */
