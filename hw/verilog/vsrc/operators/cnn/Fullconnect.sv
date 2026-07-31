module LeNet5FullConnect (
  input  wire signed [31:0] acc,
  input  wire signed [7:0]  value,
  input  wire signed [7:0]  weight,
  output wire signed [31:0] next
);
  assign next = acc + value * weight;
endmodule
