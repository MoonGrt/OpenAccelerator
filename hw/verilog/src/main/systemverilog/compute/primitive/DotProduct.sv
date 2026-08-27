// DATA_WIDTH and ACC_WIDTH are independent generation parameters; each
// product is intentionally sign-extended into the wrapping accumulator.
/* verilator lint_off WIDTH */
module DotProduct #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32,
  parameter integer ELEMENTS = 4
) (
  input  wire signed [ELEMENTS*DATA_WIDTH-1:0] lhs,
  input  wire signed [ELEMENTS*DATA_WIDTH-1:0] rhs,
  input  wire signed [ACC_WIDTH-1:0] bias,
  output reg  signed [ACC_WIDTH-1:0] result
);
  integer index;
  reg signed [2*DATA_WIDTH-1:0] product;
  always @(*) begin
    result = bias;
    for (index = 0; index < ELEMENTS; index = index + 1) begin
      product = $signed(lhs[index*DATA_WIDTH +: DATA_WIDTH]) *
                $signed(rhs[index*DATA_WIDTH +: DATA_WIDTH]);
      result = result + product;
    end
  end
endmodule
/* verilator lint_on WIDTH */
