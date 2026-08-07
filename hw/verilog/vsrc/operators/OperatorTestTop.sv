// Common combinational wrapper used by the cross-backend operator regression.
module OperatorTestTop (
  input  wire               clk,
  input  wire               reset,
  input  wire signed [7:0]  mac_lhs,
  input  wire signed [7:0]  mac_rhs,
  input  wire signed [31:0] mac_acc,
  output wire signed [31:0] mac_result,

  input  wire signed [31:0] quant_value,
  input  wire        [5:0]  quant_shift,
  input  wire               quant_round_nearest,
  input  wire               quant_unsigned_output,
  output wire        [7:0]  quant_result,

  input  wire signed [7:0]  activation_value,
  input  wire        [2:0]  activation_mode,
  input  wire        [7:0]  activation_param,
  output wire signed [7:0]  activation_result,

  input  wire signed [7:0]  pool_a,
  input  wire signed [7:0]  pool_b,
  input  wire signed [7:0]  pool_c,
  input  wire signed [7:0]  pool_d,
  input  wire               pool_mode,
  output wire signed [7:0]  pool_result,

  input  wire signed [7:0]  element_lhs,
  input  wire signed [7:0]  element_rhs,
  input  wire        [1:0]  element_mode,
  output wire signed [31:0] element_result,

  input  wire               window_input_valid,
  output wire               window_input_ready,
  input  wire signed [7:0]  window_input_data,
  output wire               window_output_valid,
  input  wire               window_output_ready,
  output wire signed [7:0]  window_0,
  output wire signed [7:0]  window_1,
  output wire signed [7:0]  window_2,
  output wire signed [7:0]  window_3,
  output wire signed [7:0]  window_4,
  output wire signed [7:0]  window_5,
  output wire signed [7:0]  window_6,
  output wire signed [7:0]  window_7,
  output wire signed [7:0]  window_8,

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
  output wire signed [7:0]  gap_output_data,

  input  wire               fifo_input_valid,
  output wire               fifo_input_ready,
  input  wire signed [7:0]  fifo_input_data,
  output wire               fifo_output_valid,
  input  wire               fifo_output_ready,
  output wire signed [7:0]  fifo_output_data,

  input  wire               concat_a_valid,
  output wire               concat_a_ready,
  input  wire signed [7:0]  concat_a_data,
  input  wire               concat_b_valid,
  output wire               concat_b_ready,
  input  wire signed [7:0]  concat_b_data,
  output wire               concat_output_valid,
  input  wire               concat_output_ready,
  output wire signed [7:0]  concat_output_data,

  input  wire               flatten_input_valid,
  output wire               flatten_input_ready,
  input  wire signed [7:0]  flatten_input_data,
  output wire               flatten_output_valid,
  input  wire               flatten_output_ready,
  output wire signed [7:0]  flatten_output_data,

  input  wire               layout_input_valid,
  output wire               layout_input_ready,
  input  wire signed [7:0]  layout_input_data,
  output wire               layout_output_valid,
  input  wire               layout_output_ready,
  output wire signed [7:0]  layout_output_data,

  input  wire               layernorm_input_valid,
  output wire               layernorm_input_ready,
  input  wire signed [7:0]  layernorm_input_data,
  output wire               layernorm_output_valid,
  input  wire               layernorm_output_ready,
  output wire signed [7:0]  layernorm_output_data
);
  wire [71:0] window_data;
  NNMac mac (
    .lhs(mac_lhs), .rhs(mac_rhs), .acc(mac_acc), .result(mac_result)
  );
  NNRequantize requantize (
    .value(quant_value), .shift(quant_shift),
    .round_nearest(quant_round_nearest),
    .unsigned_output(quant_unsigned_output), .result(quant_result)
  );
  NNActivation activation (
    .value(activation_value), .mode(activation_mode),
    .activation_param(activation_param), .result(activation_result)
  );
  NNPool2x2 pool (
    .a(pool_a), .b(pool_b), .c(pool_c), .d(pool_d),
    .mode(pool_mode), .result(pool_result)
  );
  NNElementwise elementwise (
    .lhs(element_lhs), .rhs(element_rhs), .mode(element_mode),
    .result(element_result)
  );
  NNTensorWindowBuffer #(
    .IMAGE_WIDTH(5), .IMAGE_HEIGHT(4), .KERNEL_SIZE(3), .STRIDE(1)
  ) window_buffer (
    .clk(clk), .reset(reset),
    .input_valid(window_input_valid), .input_ready(window_input_ready),
    .input_data(window_input_data),
    .output_valid(window_output_valid), .output_ready(window_output_ready),
    .output_window(window_data)
  );
  assign window_0 = window_data[7:0];
  assign window_1 = window_data[15:8];
  assign window_2 = window_data[23:16];
  assign window_3 = window_data[31:24];
  assign window_4 = window_data[39:32];
  assign window_5 = window_data[47:40];
  assign window_6 = window_data[55:48];
  assign window_7 = window_data[63:56];
  assign window_8 = window_data[71:64];

  NNConv2D #(.IN_CHANNELS(1), .KERNEL_SIZE(2)) standard_conv (
    .input_data(conv_input_data), .weight_data(conv_weight_data),
    .bias(conv_bias), .result(conv_result)
  );
  NNDepthwiseConv2D #(.KERNEL_SIZE(2)) depthwise_conv (
    .input_data(conv_input_data), .weight_data(conv_weight_data),
    .bias(conv_bias), .result(depthwise_result)
  );
  NNPointwiseConv2D #(.IN_CHANNELS(4)) pointwise_conv (
    .input_data(conv_input_data), .weight_data(conv_weight_data),
    .bias(conv_bias), .result(pointwise_result)
  );
  NNFullyConnected #(.INPUTS(4)) fully_connected (
    .input_data(conv_input_data), .weight_data(conv_weight_data),
    .bias(conv_bias), .result(fully_connected_result)
  );
  NNGlobalAveragePool #(.ELEMENTS(5)) global_average_pool (
    .clk(clk), .reset(reset),
    .input_valid(gap_input_valid), .input_ready(gap_input_ready),
    .input_data(gap_input_data), .output_valid(gap_output_valid),
    .output_ready(gap_output_ready), .output_data(gap_output_data)
  );
  NNStreamFIFO #(.DEPTH(4)) stream_fifo (
    .clk(clk), .reset(reset),
    .input_valid(fifo_input_valid), .input_ready(fifo_input_ready),
    .input_data(fifo_input_data), .output_valid(fifo_output_valid),
    .output_ready(fifo_output_ready), .output_data(fifo_output_data)
  );
  NNConcat #(.A_ELEMENTS(2), .B_ELEMENTS(3)) concat (
    .clk(clk), .reset(reset),
    .a_valid(concat_a_valid), .a_ready(concat_a_ready), .a_data(concat_a_data),
    .b_valid(concat_b_valid), .b_ready(concat_b_ready), .b_data(concat_b_data),
    .output_valid(concat_output_valid), .output_ready(concat_output_ready),
    .output_data(concat_output_data)
  );
  NNFlatten flatten (
    .input_valid(flatten_input_valid), .input_ready(flatten_input_ready),
    .input_data(flatten_input_data), .output_valid(flatten_output_valid),
    .output_ready(flatten_output_ready), .output_data(flatten_output_data)
  );
  NNLayoutConvert #(
    .CHANNELS(2), .HEIGHT(2), .WIDTH(2), .CHW_TO_HWC(1)
  ) layout_convert (
    .clk(clk), .reset(reset),
    .input_valid(layout_input_valid), .input_ready(layout_input_ready),
    .input_data(layout_input_data), .output_valid(layout_output_valid),
    .output_ready(layout_output_ready), .output_data(layout_output_data)
  );
  NNLayerNorm #(.ELEMENTS(4), .OUTPUT_SCALE(32)) layer_norm (
    .clk(clk), .reset(reset),
    .input_valid(layernorm_input_valid), .input_ready(layernorm_input_ready),
    .input_data(layernorm_input_data), .output_valid(layernorm_output_valid),
    .output_ready(layernorm_output_ready), .output_data(layernorm_output_data)
  );
endmodule
