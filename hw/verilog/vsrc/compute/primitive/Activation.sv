// ReLU followed by the bit-exact power-of-two quantization used by LeNet-5.
module LeNet5Activation (
  input  wire signed [31:0] value,
  input  wire [5:0]         shift,
  output wire signed [7:0]  result
);
  reg signed [63:0] rounded;
  reg signed [7:0] quantized;

  always @(*) begin
    rounded = {{32{value[31]}}, value};
    quantized = 8'sd0;
    if (value > 0) begin
      if (shift != 0)
        rounded = (rounded + (64'sd1 <<< (shift - 1))) >>> shift;
      if (rounded > 127)
        quantized = 8'sd127;
      else
        quantized = rounded[7:0];
    end
  end

  assign result = quantized;
endmodule
