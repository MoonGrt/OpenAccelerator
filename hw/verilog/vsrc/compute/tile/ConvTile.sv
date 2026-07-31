module LeNet5Convolution (
  input  wire signed [31:0] acc,
  input  wire signed [7:0]  lhs,
  input  wire signed [7:0]  rhs,
  output wire signed [31:0] next
);
  assign next = acc + lhs * rhs;
endmodule
