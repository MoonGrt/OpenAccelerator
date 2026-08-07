// Flatten is a shape-only operation; payload and backpressure pass through.
module NNFlatten (
  input  wire              input_valid,
  output wire              input_ready,
  input  wire signed [7:0] input_data,
  output wire              output_valid,
  input  wire              output_ready,
  output wire signed [7:0] output_data
);
  assign input_ready = output_ready;
  assign output_valid = input_valid;
  assign output_data = input_data;
endmodule
