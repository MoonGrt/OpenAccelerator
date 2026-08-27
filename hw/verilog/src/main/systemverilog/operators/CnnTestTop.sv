// Convolution, pooling and dense family used by the component test.
module CnnTestTop (
  input  wire               clk,
  input  wire               reset,
  input  wire signed [7:0]  pool_a,
  input  wire signed [7:0]  pool_b,
  input  wire signed [7:0]  pool_c,
  input  wire signed [7:0]  pool_d,
  input  wire               pool_mode,
  output wire signed [7:0]  pool_result,
  input  wire        [31:0] conv_input_data,
  input  wire        [31:0] conv_weight_data,
  input  wire signed [31:0] conv_bias,
  output wire signed [31:0] conv_result,
  output wire signed [31:0] depthwise_result,
  output wire signed [31:0] pointwise_result,
  output wire signed [31:0] fully_connected_result,
  input  wire               gap_input_valid,
  output wire               gap_input_ready,
  input  wire signed [7:0]  gap_input_data,
  output wire               gap_output_valid,
  input  wire               gap_output_ready,
  output wire signed [7:0]  gap_output_data
);
  Pool2D pool (
    .a(pool_a), .b(pool_b), .c(pool_c), .d(pool_d),
    .mode(pool_mode), .result(pool_result)
  );
  Conv2D #(.IN_CHANNELS(1), .KERNEL_SIZE(2)) standard_conv (
    .input_data(conv_input_data), .weight_data(conv_weight_data),
    .bias(conv_bias), .result(conv_result)
  );
  DepthwiseConv2D #(.KERNEL_SIZE(2)) depthwise_conv (
    .input_data(conv_input_data), .weight_data(conv_weight_data),
    .bias(conv_bias), .result(depthwise_result)
  );
  PointwiseConv2D #(.IN_CHANNELS(4)) pointwise_conv (
    .input_data(conv_input_data), .weight_data(conv_weight_data),
    .bias(conv_bias), .result(pointwise_result)
  );
  FullyConnected #(.INPUTS(4)) fully_connected (
    .input_data(conv_input_data), .weight_data(conv_weight_data),
    .bias(conv_bias), .result(fully_connected_result)
  );
  GlobalAveragePool #(.ELEMENTS(5)) global_average_pool (
    .clk(clk), .reset(reset),
    .input_valid(gap_input_valid), .input_ready(gap_input_ready),
    .input_data(gap_input_data), .output_valid(gap_output_valid),
    .output_ready(gap_output_ready), .output_data(gap_output_data)
  );
endmodule
