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
  output wire signed [7:0]  activation_result
);
  Mac mac (
    .lhs(mac_lhs), .rhs(mac_rhs), .acc(mac_acc), .result(mac_result)
  );
  DotProduct #(.ELEMENTS(4)) dot_product (
    .lhs(dot_lhs), .rhs(dot_rhs), .bias(dot_bias), .result(dot_result)
  );
  ActivationLut activation_lut (
    .value(lut_value), .mode(lut_mode), .result(lut_result)
  );
  Requantize requantize (
    .value(quant_value), .shift(quant_shift),
    .round_nearest(quant_round_nearest),
    .unsigned_output(quant_unsigned_output), .result(quant_result)
  );
  Activation activation (
    .value(activation_value), .mode(activation_mode),
    .activation_param(activation_param), .result(activation_result)
  );
endmodule
