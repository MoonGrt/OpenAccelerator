// Runtime-selectable signed int8/int4 weight dot product.
// Compact element zero occupies the least-significant nibble.
/* verilator lint_off WIDTH */
module MixedPrecisionDotProduct #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32,
  parameter integer ELEMENTS = 4
) (
  input  wire signed [ELEMENTS*DATA_WIDTH-1:0] lhs,
  input  wire signed [ELEMENTS*DATA_WIDTH-1:0] dense_weights,
  input  wire        [ELEMENTS*4-1:0]          compact_weights,
  input  wire                                  use_int4,
  input  wire signed [ACC_WIDTH-1:0]           bias,
  output reg  signed [ACC_WIDTH-1:0]           result
);
  integer index;
  reg signed [DATA_WIDTH-1:0] selected_weight;
  reg signed [2*DATA_WIDTH-1:0] product;

  always @(*) begin
    result = bias;
    for (index = 0; index < ELEMENTS; index = index + 1) begin
      selected_weight = use_int4
          ? {{(DATA_WIDTH-4){compact_weights[index*4+3]}}, compact_weights[index*4 +: 4]}
          : $signed(dense_weights[index*DATA_WIDTH +: DATA_WIDTH]);
      product = $signed(lhs[index*DATA_WIDTH +: DATA_WIDTH]) * selected_weight;
      result = result + product;
    end
  end
endmodule
/* verilator lint_on WIDTH */
