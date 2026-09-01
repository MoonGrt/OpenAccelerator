// One signed scalar MAC step for schedulers that do not select MatMulEngine.
module MatMulNode (
  input  wire signed [31:0] operand_a,
  input  wire signed [31:0] operand_b,
  input  wire signed [63:0] accumulator,
  input  wire               first,
  output wire signed [63:0] next_value
);
  assign next_value = (first ? 64'sd0 : accumulator) + operand_a * operand_b;
endmodule
