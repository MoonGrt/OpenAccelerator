// One per-channel fixed-point scale operation.
//
// The scheduler selects the multiplier and shift for the current output
// channel. This core performs signed multiplication, nearest rounding with
// ties away from zero, and signed DATA_WIDTH saturation.
module PerChannelRequantize #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32,
  parameter integer MULTIPLIER_WIDTH = 32,
  parameter integer INTERNAL_WIDTH =
      (ACC_WIDTH + MULTIPLIER_WIDTH > 65) ? ACC_WIDTH + MULTIPLIER_WIDTH : 65
) (
  input  wire signed [ACC_WIDTH-1:0]        value,
  input  wire signed [MULTIPLIER_WIDTH-1:0] multiplier,
  input  wire        [5:0]                  shift,
  output reg  signed [DATA_WIDTH-1:0]        result
);
  localparam signed [INTERNAL_WIDTH-1:0] MAX_VALUE =
      ({{(INTERNAL_WIDTH-1){1'b0}}, 1'b1} <<< (DATA_WIDTH - 1)) - 1;
  localparam signed [INTERNAL_WIDTH-1:0] MIN_VALUE =
      -( {{(INTERNAL_WIDTH-1){1'b0}}, 1'b1} <<< (DATA_WIDTH - 1));

  reg signed [INTERNAL_WIDTH-1:0] product;
  reg signed [INTERNAL_WIDTH-1:0] magnitude;
  reg signed [INTERNAL_WIDTH-1:0] rounding_bias;
  reg signed [INTERNAL_WIDTH-1:0] scaled;

  always @(*) begin
    product = value * multiplier;
    magnitude = product < 0 ? -product : product;
    rounding_bias = shift == 0
        ? 0
        : ({{(INTERNAL_WIDTH-1){1'b0}}, 1'b1} <<< (shift - 1));
    scaled = shift == 0
        ? product
        : (product < 0
            ? -((magnitude + rounding_bias) >>> shift)
            : ((magnitude + rounding_bias) >>> shift));

    if (scaled > MAX_VALUE)
      result = MAX_VALUE[DATA_WIDTH-1:0];
    else if (scaled < MIN_VALUE)
      result = MIN_VALUE[DATA_WIDTH-1:0];
    else
      result = scaled[DATA_WIDTH-1:0];
  end

  initial begin
    if (DATA_WIDTH < 4 || DATA_WIDTH > 16 || ACC_WIDTH < 16 || ACC_WIDTH > 64)
      $error("PerChannelRequantize width parameters are out of range");
  end
endmodule
