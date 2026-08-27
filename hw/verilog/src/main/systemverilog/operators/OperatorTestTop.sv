// Common combinational wrapper used by the cross-backend operator regression.
module OperatorTestTop (
  input  wire               clk,
  input  wire               reset,
  input  wire signed [7:0]  mac_lhs,
  input  wire signed [7:0]  mac_rhs,
  input  wire signed [31:0] mac_acc,
  output wire signed [31:0] mac_result,

  input  wire signed [31:0] dot_lhs,
  input  wire signed [31:0] dot_rhs,
  input  wire signed [31:0] dot_bias,
  output wire signed [31:0] dot_result,

  input  wire signed [7:0]  lut_value,
  input  wire        [1:0]  lut_mode,
  output wire signed [7:0]  lut_result,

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
  PrimitiveTestTop primitive_tests (
    .mac_lhs(mac_lhs), .mac_rhs(mac_rhs), .mac_acc(mac_acc),
    .mac_result(mac_result),
    .dot_lhs(dot_lhs), .dot_rhs(dot_rhs), .dot_bias(dot_bias),
    .dot_result(dot_result), .lut_value(lut_value), .lut_mode(lut_mode),
    .lut_result(lut_result), .quant_value(quant_value),
    .quant_shift(quant_shift), .quant_round_nearest(quant_round_nearest),
    .quant_unsigned_output(quant_unsigned_output), .quant_result(quant_result),
    .activation_value(activation_value), .activation_mode(activation_mode),
    .activation_param(activation_param), .activation_result(activation_result)
  );
  CnnTestTop cnn_tests (.*);
  TensorTestTop tensor_tests (.*);
  MemoryStreamTestTop memory_stream_tests (.*);
  NormalizationTestTop normalization_tests (
    .clk(clk), .reset(reset), .input_valid(layernorm_input_valid),
    .input_ready(layernorm_input_ready), .input_data(layernorm_input_data),
    .output_valid(layernorm_output_valid), .output_ready(layernorm_output_ready),
    .output_data(layernorm_output_data)
  );
endmodule
