// 1x1 pointwise convolution dot product across the input channels.
module NNPointwiseConv2D #(
  parameter integer IN_CHANNELS = 4,
  parameter integer TAPS = IN_CHANNELS
) (
  input  wire [TAPS*8-1:0]  input_data,
  input  wire [TAPS*8-1:0]  weight_data,
  input  wire signed [31:0] bias,
  output wire signed [31:0] result
);
  NNConvDot #(.TAPS(TAPS)) dot (
    .input_data(input_data), .weight_data(weight_data),
    .bias(bias), .result(result)
  );
endmodule
