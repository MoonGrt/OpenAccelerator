// Signed activation dot product with packed signed int4 weights.
// Element zero occupies the least-significant nibble of weights.
/* verilator lint_off WIDTH */
module Int4DotProduct #(
  parameter integer DATA_WIDTH = 8,
  parameter integer WEIGHT_WIDTH = 4,
  parameter integer ACC_WIDTH = 32,
  parameter integer ELEMENTS = 4
) (
  input  wire signed [ELEMENTS*DATA_WIDTH-1:0]   lhs,
  input  wire signed [ELEMENTS*WEIGHT_WIDTH-1:0] weights,
  input  wire signed [ACC_WIDTH-1:0]             bias,
  output reg  signed [ACC_WIDTH-1:0]             result
);
  integer index;
  reg signed [DATA_WIDTH+WEIGHT_WIDTH-1:0] product;

  always @(*) begin
    result = bias;
    for (index = 0; index < ELEMENTS; index = index + 1) begin
      product = $signed(lhs[index*DATA_WIDTH +: DATA_WIDTH]) *
                $signed(weights[index*WEIGHT_WIDTH +: WEIGHT_WIDTH]);
      result = result + product;
    end
  end
endmodule
/* verilator lint_on WIDTH */
