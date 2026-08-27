module ArgMax #(
  parameter integer DATA_WIDTH=32,
  parameter integer ELEMENTS=10,
  parameter integer INDEX_WIDTH=16
) (
  input wire clk, input wire reset,
  input wire input_valid, output wire input_ready,
  input wire signed [DATA_WIDTH-1:0] input_data,
  output wire output_valid, input wire output_ready,
  output wire [INDEX_WIDTH-1:0] output_index
);
  integer index;
  reg full;
  reg signed [DATA_WIDTH-1:0] best_value;
  reg [INDEX_WIDTH-1:0] best_index;
  assign input_ready = !full;
  assign output_valid = full;
  assign output_index = best_index;
  always @(posedge clk) begin
    if (reset) begin index<=0; full<=0; best_value<=0; best_index<=0; end
    else if (full && output_ready) begin index<=0; full<=0; end
    else if (input_valid && input_ready) begin
      if (index == 0 || input_data > best_value) begin best_value<=input_data; best_index<=index[INDEX_WIDTH-1:0]; end
      if (index == ELEMENTS-1) full<=1; else index<=index+1;
    end
  end
endmodule
