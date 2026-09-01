// One bit-exact MAC step for standard, grouped, depthwise, and pointwise convolution.
module ConvNode (
  input  wire signed [31:0] sample,
  input  wire signed [31:0] weight,
  input  wire signed [31:0] bias,
  input  wire signed [63:0] accumulator,
  input  wire               first,
  input  wire               sample_valid,
  output wire signed [63:0] next_value
);
  wire signed [63:0] initial_value = first ? {{32{bias[31]}}, bias} : accumulator;
  wire signed [31:0] selected_sample = sample_valid ? sample : 32'sd0;
  assign next_value = initial_value + selected_sample * weight;
endmodule
