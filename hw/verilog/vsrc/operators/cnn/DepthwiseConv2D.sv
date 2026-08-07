// Depthwise convolution dot product for one channel and output pixel.
module NNDepthwiseConv2D #(
  parameter integer KERNEL_SIZE = 3,
  parameter integer TAPS = KERNEL_SIZE * KERNEL_SIZE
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
