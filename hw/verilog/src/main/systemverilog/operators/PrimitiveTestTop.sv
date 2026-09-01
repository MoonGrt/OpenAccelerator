// Arithmetic and activation family used by the cross-backend component test.
module PrimitiveTestTop (
  input  wire signed [7:0]  mac_lhs,
  input  wire signed [7:0]  mac_rhs,
  input  wire signed [31:0] mac_acc,
  output wire signed [31:0] mac_result,
  input  wire signed [31:0] dot_lhs,
  input  wire signed [31:0] dot_rhs,
  input  wire signed [31:0] dot_bias,
  output wire signed [31:0] dot_result,
  input  wire signed [31:0] int4_lhs,
  input  wire        [15:0] int4_weights,
  input  wire signed [31:0] int4_bias,
  output wire signed [31:0] int4_result,
  input  wire signed [31:0] mixed_lhs,
  input  wire signed [31:0] mixed_dense_weights,
  input  wire        [15:0] mixed_compact_weights,
  input  wire               mixed_use_int4,
  input  wire signed [31:0] mixed_bias,
  output wire signed [31:0] mixed_result,
  input  wire signed [31:0] sparse_lhs,
  input  wire signed [31:0] sparse_dense_weights,
  input  wire signed [15:0] sparse_compact_weights,
  input  wire        [3:0]  sparse_indices,
  input  wire               sparse_use_2of4,
  input  wire signed [31:0] sparse_bias,
  output wire               sparse_pattern_valid,
  output wire signed [31:0] sparse_result,
  input  wire signed [7:0]  lut_value,
  input  wire        [1:0]  lut_mode,
  output wire signed [7:0]  lut_result,
  input  wire signed [31:0] quant_value,
  input  wire        [5:0]  quant_shift,
  input  wire               quant_round_nearest,
  input  wire               quant_unsigned_output,
  output wire        [7:0]  quant_result,
  input  wire signed [31:0] channel_quant_value,
  input  wire signed [31:0] channel_quant_multiplier,
  input  wire        [5:0]  channel_quant_shift,
  output wire signed [7:0]  channel_quant_result,
  input  wire signed [7:0]  activation_value,
  input  wire        [2:0]  activation_mode,
  input  wire        [7:0]  activation_param,
  output wire signed [7:0]  activation_result
);
  Mac mac (
    .lhs(mac_lhs), .rhs(mac_rhs), .acc(mac_acc), .result(mac_result)
  );
  DotProduct #(.ELEMENTS(4)) dot_product (
    .lhs(dot_lhs), .rhs(dot_rhs), .bias(dot_bias), .result(dot_result)
  );
  Int4DotProduct #(.ELEMENTS(4)) int4_dot_product (
    .lhs(int4_lhs), .weights(int4_weights), .bias(int4_bias), .result(int4_result)
  );
  MixedPrecisionDotProduct #(.ELEMENTS(4)) mixed_precision_dot_product (
    .lhs(mixed_lhs), .dense_weights(mixed_dense_weights),
    .compact_weights(mixed_compact_weights), .use_int4(mixed_use_int4),
    .bias(mixed_bias), .result(mixed_result)
  );
  Sparse2of4DotProduct sparse_2of4_dot_product (
    .lhs(sparse_lhs), .dense_weights(sparse_dense_weights),
    .sparse_weights(sparse_compact_weights), .sparse_indices(sparse_indices),
    .use_sparse(sparse_use_2of4), .bias(sparse_bias),
    .pattern_valid(sparse_pattern_valid), .result(sparse_result)
  );
  ActivationLut activation_lut (
    .value(lut_value), .mode(lut_mode), .result(lut_result)
  );
  Requantize requantize (
    .value(quant_value), .shift(quant_shift),
    .round_nearest(quant_round_nearest),
    .unsigned_output(quant_unsigned_output), .result(quant_result)
  );
  PerChannelRequantize per_channel_requantize (
    .value(channel_quant_value), .multiplier(channel_quant_multiplier),
    .shift(channel_quant_shift), .result(channel_quant_result)
  );
  Activation activation (
    .value(activation_value), .mode(activation_mode),
    .activation_param(activation_param), .result(activation_result)
  );
endmodule
