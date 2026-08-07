// Generic signed-int8 elementwise arithmetic with an int32 result.
module NNElementwise (
  input  wire signed [7:0]  lhs,
  input  wire signed [7:0]  rhs,
  input  wire        [1:0]  mode,
  output reg  signed [31:0] result
);
  reg signed [15:0] product;

  always @(*) begin
    product = lhs * rhs;
    case (mode)
      2'd0: result = {{24{lhs[7]}}, lhs} + {{24{rhs[7]}}, rhs};
      2'd1: result = {{16{product[15]}}, product};
      2'd2: result = lhs >= rhs ? {{24{lhs[7]}}, lhs} : {{24{rhs[7]}}, rhs};
      default: result = lhs <= rhs ? {{24{lhs[7]}}, lhs} : {{24{rhs[7]}}, rhs};
    endcase
  end
endmodule
