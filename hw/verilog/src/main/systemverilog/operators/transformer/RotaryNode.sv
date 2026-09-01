// Combinational arithmetic core for one RoPE even/odd pair.
module RotaryNode #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32,
  parameter integer COEFF_WIDTH = 16,
  parameter integer COEFF_FRACTION_BITS = 14
) (
  input  wire signed [DATA_WIDTH-1:0]  input_even,
  input  wire signed [DATA_WIDTH-1:0]  input_odd,
  input  wire signed [COEFF_WIDTH-1:0] input_cos,
  input  wire signed [COEFF_WIDTH-1:0] input_sin,
  output wire signed [DATA_WIDTH-1:0]  output_even,
  output wire signed [DATA_WIDTH-1:0]  output_odd
);
  localparam integer PRODUCT_WIDTH = DATA_WIDTH + COEFF_WIDTH;
  localparam signed [ACC_WIDTH-1:0] ROUND_BIAS = 1 <<< (COEFF_FRACTION_BITS - 1);
  localparam signed [ACC_WIDTH-1:0] DATA_MAXIMUM = (1 <<< (DATA_WIDTH - 1)) - 1;
  localparam signed [ACC_WIDTH-1:0] DATA_MINIMUM = -(1 <<< (DATA_WIDTH - 1));

  wire signed [PRODUCT_WIDTH-1:0] even_cos_product = input_even * input_cos;
  wire signed [PRODUCT_WIDTH-1:0] odd_sin_product = input_odd * input_sin;
  wire signed [PRODUCT_WIDTH-1:0] even_sin_product = input_even * input_sin;
  wire signed [PRODUCT_WIDTH-1:0] odd_cos_product = input_odd * input_cos;

  wire signed [ACC_WIDTH-1:0] even_cos =
      {{(ACC_WIDTH-PRODUCT_WIDTH){even_cos_product[PRODUCT_WIDTH-1]}}, even_cos_product};
  wire signed [ACC_WIDTH-1:0] odd_sin =
      {{(ACC_WIDTH-PRODUCT_WIDTH){odd_sin_product[PRODUCT_WIDTH-1]}}, odd_sin_product};
  wire signed [ACC_WIDTH-1:0] even_sin =
      {{(ACC_WIDTH-PRODUCT_WIDTH){even_sin_product[PRODUCT_WIDTH-1]}}, even_sin_product};
  wire signed [ACC_WIDTH-1:0] odd_cos =
      {{(ACC_WIDTH-PRODUCT_WIDTH){odd_cos_product[PRODUCT_WIDTH-1]}}, odd_cos_product};
  wire signed [ACC_WIDTH-1:0] rotated_even = even_cos - odd_sin;
  wire signed [ACC_WIDTH-1:0] rotated_odd = even_sin + odd_cos;

  function automatic signed [DATA_WIDTH-1:0] rounded_saturate(
    input signed [ACC_WIDTH-1:0] value
  );
    reg signed [ACC_WIDTH-1:0] magnitude;
    reg signed [ACC_WIDTH-1:0] rounded_magnitude;
    reg signed [ACC_WIDTH-1:0] rounded;
    begin
      magnitude = value < 0 ? -value : value;
      rounded_magnitude = (magnitude + ROUND_BIAS) >>> COEFF_FRACTION_BITS;
      rounded = value < 0 ? -rounded_magnitude : rounded_magnitude;
      if (rounded > DATA_MAXIMUM)
        rounded_saturate = DATA_MAXIMUM[DATA_WIDTH-1:0];
      else if (rounded < DATA_MINIMUM)
        rounded_saturate = DATA_MINIMUM[DATA_WIDTH-1:0];
      else
        rounded_saturate = rounded[DATA_WIDTH-1:0];
    end
  endfunction

  assign output_even = rounded_saturate(rotated_even);
  assign output_odd = rounded_saturate(rotated_odd);

  initial begin
    if (DATA_WIDTH < 4 || DATA_WIDTH > 16)
      $error("RotaryNode requires 4 <= DATA_WIDTH <= 16");
    if (COEFF_WIDTH < 2 || COEFF_FRACTION_BITS < 1 ||
        COEFF_FRACTION_BITS >= COEFF_WIDTH)
      $error("RotaryNode coefficient format is invalid");
    if (ACC_WIDTH < PRODUCT_WIDTH + 1 || ACC_WIDTH > 64)
      $error("RotaryNode accumulator width is insufficient");
  end
endmodule
