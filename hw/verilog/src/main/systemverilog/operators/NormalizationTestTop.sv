// Normalization family used by the component test.
module NormalizationTestTop (
  input  wire              clk,
  input  wire              reset,
  input  wire              input_valid,
  output wire              input_ready,
  input  wire signed [7:0] input_data,
  output wire              output_valid,
  input  wire              output_ready,
  output wire signed [7:0] output_data
);
  LayerNorm #(.ELEMENTS(4), .OUTPUT_SCALE(32)) layer_norm (
    .clk(clk), .reset(reset),
    .input_valid(input_valid), .input_ready(input_ready),
    .input_data(input_data), .output_valid(output_valid),
    .output_ready(output_ready), .output_data(output_data)
  );
endmodule
