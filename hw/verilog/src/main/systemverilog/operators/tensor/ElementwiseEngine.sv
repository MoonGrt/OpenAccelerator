// Arithmetic is widened to ACC_WIDTH and explicitly saturated at the output.
/* verilator lint_off WIDTH */
module ElementwiseEngine #(
  parameter integer DATA_WIDTH=8,
  parameter integer ACC_WIDTH=32
) (
  input wire signed [DATA_WIDTH-1:0] lhs,
  input wire signed [DATA_WIDTH-1:0] rhs,
  input wire [1:0] mode,
  input wire [5:0] shift,
  output reg signed [DATA_WIDTH-1:0] result
);
  reg signed [ACC_WIDTH-1:0] value, magnitude;
  always @(*) begin
    case (mode)
      0: value = lhs + rhs;
      1: begin
        value = lhs * rhs; magnitude = value < 0 ? -value : value;
        if (shift != 0) value = value < 0 ? -((magnitude + (1 << (shift-1))) >>> shift) : ((magnitude + (1 << (shift-1))) >>> shift);
      end
      2: value = lhs > rhs ? lhs : rhs;
      default: value = lhs < rhs ? lhs : rhs;
    endcase
    result = value > ((1 << (DATA_WIDTH-1))-1) ? ((1 << (DATA_WIDTH-1))-1) :
             value < -(1 << (DATA_WIDTH-1)) ? -(1 << (DATA_WIDTH-1)) : value;
  end
endmodule
/* verilator lint_on WIDTH */
