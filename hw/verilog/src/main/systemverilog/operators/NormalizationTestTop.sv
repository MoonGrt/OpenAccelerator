// Normalization family used by the component test.
module NormalizationTestTop (
  input  wire              clk,
  input  wire              reset,
  input  wire              input_valid,
  output wire              input_ready,
  input  wire signed [7:0] input_data,
  output wire              output_valid,
  input  wire              output_ready,
  output wire signed [7:0] output_data,
  input  wire              rms_input_valid,
  output wire              rms_input_ready,
  input  wire signed [7:0] rms_input_data,
  input  wire signed [7:0] rms_input_gamma,
  output wire              rms_output_valid,
  input  wire              rms_output_ready,
  output wire signed [7:0] rms_output_data,
  input  wire              masked_input_valid,
  output wire              masked_input_ready,
  input  wire signed [7:0] masked_input_data,
  input  wire              masked_input_mask,
  output wire              masked_output_valid,
  input  wire              masked_output_ready,
  output wire signed [7:0] masked_output_data,
  input  wire               rope_input_valid,
  output wire               rope_input_ready,
  input  wire signed [7:0]  rope_input_even,
  input  wire signed [7:0]  rope_input_odd,
  input  wire signed [15:0] rope_input_cos,
  input  wire signed [15:0] rope_input_sin,
  output wire               rope_output_valid,
  input  wire               rope_output_ready,
  output wire signed [7:0]  rope_output_even,
  output wire signed [7:0]  rope_output_odd
);
  LayerNorm #(.ELEMENTS(4), .OUTPUT_SCALE(32)) layer_norm (
    .clk(clk), .reset(reset),
    .input_valid(input_valid), .input_ready(input_ready),
    .input_data(input_data), .output_valid(output_valid),
    .output_ready(output_ready), .output_data(output_data)
  );

  RMSNorm #(.ELEMENTS(4), .DATA_WIDTH(8), .ACC_WIDTH(32)) rms_norm (
    .clk(clk), .reset(reset),
    .input_valid(rms_input_valid), .input_ready(rms_input_ready),
    .input_data(rms_input_data), .input_gamma(rms_input_gamma),
    .output_valid(rms_output_valid), .output_ready(rms_output_ready),
    .output_data(rms_output_data)
  );

  MaskedSoftmax #(.ELEMENTS(4), .DATA_WIDTH(8), .ACC_WIDTH(32)) masked_softmax (
    .clk(clk), .reset(reset),
    .input_valid(masked_input_valid), .input_ready(masked_input_ready),
    .input_data(masked_input_data), .input_mask(masked_input_mask),
    .output_valid(masked_output_valid), .output_ready(masked_output_ready),
    .output_data(masked_output_data)
  );

  RotaryPositionEmbedding #(.DATA_WIDTH(8), .ACC_WIDTH(32)) rope (
    .clk(clk), .reset(reset),
    .input_valid(rope_input_valid), .input_ready(rope_input_ready),
    .input_even(rope_input_even), .input_odd(rope_input_odd),
    .input_cos(rope_input_cos), .input_sin(rope_input_sin),
    .output_valid(rope_output_valid), .output_ready(rope_output_ready),
    .output_even(rope_output_even), .output_odd(rope_output_odd)
  );
endmodule
