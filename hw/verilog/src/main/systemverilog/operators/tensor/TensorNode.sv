// Bit-exact elementwise datapath for statically mapped tensor nodes.
/* verilator lint_off WIDTH */
module TensorNode (
  input  wire        [7:0]  opcode,
  input  wire signed [31:0] input0,
  input  wire signed [31:0] input1,
  input  wire signed [31:0] multiplier,
  input  wire        [5:0]  right_shift,
  input  wire signed [31:0] divisor,
  input  wire        [5:0]  shift,
  input  wire               has_shift,
  output reg  signed [63:0] result
);
  import OpenAccelOpcodePkg::*;

  function automatic signed [63:0] round_div(
    input signed [63:0] value,
    input signed [63:0] scale
  );
    reg signed [63:0] magnitude;
    begin
      magnitude = value < 0 ? -value : value;
      round_div = value < 0
          ? -((magnitude + scale / 2) / scale)
          : ((magnitude + scale / 2) / scale);
    end
  endfunction

  function automatic signed [63:0] requant(input signed [63:0] value);
    begin
      if (has_shift)
        requant = round_div(value, 64'sd1 <<< shift);
      else if (multiplier > 0)
        requant = round_div(value * multiplier, 64'sd1 <<< right_shift);
      else if (divisor > 0)
        requant = round_div(value, divisor);
      else
        requant = value;
    end
  endfunction

  always @(*) begin
    result = input0;
    case (opcode)
      OP_ADD: result = input0 + input1;
      OP_TENSOR_MUL: result = requant(input0 * input1);
      OP_TENSOR_MAX: result = input0 > input1 ? input0 : input1;
      OP_TENSOR_MIN: result = input0 < input1 ? input0 : input1;
      OP_REQUANTIZE: result = requant(input0);
      default: result = input0;
    endcase
  end
endmodule
/* verilator lint_on WIDTH */
