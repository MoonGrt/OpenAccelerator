// Bit-exact power-of-two requantization and int8/uint8 saturation.
module NNRequantize (
  input  wire signed [31:0] value,
  input  wire        [5:0] shift,
  input  wire              round_nearest,
  input  wire              unsigned_output,
  output reg         [7:0] result
);
  reg signed [63:0] extended;
  reg signed [63:0] magnitude;
  reg signed [63:0] scaled;
  reg signed [63:0] rounding_bias;

  always @(*) begin
    extended = {{32{value[31]}}, value};
    magnitude = value[31] ? -extended : extended;
    rounding_bias = 64'sd0;

    if (shift == 0) begin
      scaled = extended;
    end else if (round_nearest) begin
      rounding_bias = 64'sd1 <<< (shift - 1);
      scaled = (magnitude + rounding_bias) >>> shift;
      if (value[31])
        scaled = -scaled;
    end else begin
      scaled = extended >>> shift;
    end

    if (unsigned_output) begin
      if (scaled < 0)
        result = 8'd0;
      else if (scaled > 255)
        result = 8'd255;
      else
        result = scaled[7:0];
    end else begin
      if (scaled < -128)
        result = 8'h80;
      else if (scaled > 127)
        result = 8'h7f;
      else
        result = scaled[7:0];
    end
  end
endmodule
