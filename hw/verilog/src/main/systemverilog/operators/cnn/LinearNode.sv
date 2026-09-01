// One bit-exact multiply-accumulate step for a mapped Linear operator.
//
// The surrounding scheduler owns tensor addresses and requantization. Keeping
// this arithmetic boundary explicit gives all three backends the same reusable
// LinearNode contract.
module LinearNode #(
  parameter integer ACTIVATION_WIDTH = 8,
  parameter integer WEIGHT_WIDTH = 8
) (
  input  wire signed [31:0] activation,
  input  wire signed [31:0] weight,
  input  wire signed [31:0] bias,
  input  wire signed [63:0] accumulator,
  input  wire               first,
  output wire signed [63:0] next_value
);
  initial begin
    if (ACTIVATION_WIDTH < 1 || ACTIVATION_WIDTH > 32)
      $fatal(1, "ACTIVATION_WIDTH must be between 1 and 32");
    if (WEIGHT_WIDTH != 4 && WEIGHT_WIDTH != 8)
      $fatal(1, "WEIGHT_WIDTH must be 4 or 8");
  end

  wire signed [ACTIVATION_WIDTH-1:0] activation_narrow =
      activation[ACTIVATION_WIDTH-1:0];
  wire signed [WEIGHT_WIDTH-1:0] weight_narrow = weight[WEIGHT_WIDTH-1:0];
  wire _unused_weight_upper = &{1'b0, weight[31:WEIGHT_WIDTH]};
  generate
    if (ACTIVATION_WIDTH < 32) begin : gen_unused_activation_upper
      wire _unused_activation_upper = &{1'b0, activation[31:ACTIVATION_WIDTH]};
    end
  endgenerate
  wire signed [ACTIVATION_WIDTH+WEIGHT_WIDTH-1:0] product =
      activation_narrow * weight_narrow;
  wire signed [63:0] initial_value = first ? {{32{bias[31]}}, bias} : accumulator;
  assign next_value = initial_value +
      {{(64-ACTIVATION_WIDTH-WEIGHT_WIDTH){product[ACTIVATION_WIDTH+WEIGHT_WIDTH-1]}}, product};
endmodule
