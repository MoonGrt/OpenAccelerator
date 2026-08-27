// The affine product is deliberately widened before rounding and saturation.
/* verilator lint_off WIDTH */
module BatchNorm #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32
) (
  input  wire signed [DATA_WIDTH-1:0] value,
  input  wire signed [ACC_WIDTH-1:0] multiplier,
  input  wire signed [ACC_WIDTH-1:0] bias,
  input  wire [5:0] shift,
  output reg  signed [DATA_WIDTH-1:0] result
);
  reg signed [2*ACC_WIDTH-1:0] scaled;
  reg signed [2*ACC_WIDTH-1:0] magnitude;
  reg signed [2*ACC_WIDTH-1:0] rounded;
  localparam signed [ACC_WIDTH-1:0] MAXIMUM = (1 <<< (DATA_WIDTH-1)) - 1;
  localparam signed [ACC_WIDTH-1:0] MINIMUM = -(1 <<< (DATA_WIDTH-1));
  always @(*) begin
    scaled = value * multiplier + bias;
    magnitude = scaled < 0 ? -scaled : scaled;
    rounded = shift == 0 ? scaled :
      (scaled < 0 ? -((magnitude + (1 <<< (shift-1))) >>> shift)
                  : ((magnitude + (1 <<< (shift-1))) >>> shift));
    result = rounded > MAXIMUM ? MAXIMUM[DATA_WIDTH-1:0] :
             rounded < MINIMUM ? MINIMUM[DATA_WIDTH-1:0] : rounded[DATA_WIDTH-1:0];
  end
endmodule
/* verilator lint_on WIDTH */
