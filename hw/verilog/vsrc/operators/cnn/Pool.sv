module LeNet5MaxPool (
  input  wire signed [7:0] a,
  input  wire signed [7:0] b,
  input  wire signed [7:0] c,
  input  wire signed [7:0] d,
  output wire signed [7:0] result
);
  wire signed [7:0] ab = a > b ? a : b;
  wire signed [7:0] cd = c > d ? c : d;
  assign result = ab > cd ? ab : cd;
endmodule
