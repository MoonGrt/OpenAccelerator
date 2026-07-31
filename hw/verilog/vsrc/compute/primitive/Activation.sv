module LeNet5ReLU (
  input  wire signed [31:0] value,
  output wire signed [7:0]  result
);
  wire signed [31:0] shifted = value >>> 10;
  assign result = value > 0 ? shifted[7:0] : 8'sd0;
endmodule
