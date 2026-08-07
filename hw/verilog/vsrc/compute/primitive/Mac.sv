// Generic signed int8 multiply-accumulate primitive.
module NNMac (
  input  wire signed [7:0]  lhs,
  input  wire signed [7:0]  rhs,
  input  wire signed [31:0] acc,
  output wire signed [31:0] result
);
  wire signed [15:0] product = lhs * rhs;
  assign result = acc + {{16{product[15]}}, product};
endmodule
