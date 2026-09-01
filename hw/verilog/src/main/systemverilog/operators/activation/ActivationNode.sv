// Bit-exact activation datapath used by generated network mappings.
/* verilator lint_off WIDTH */
module ActivationNode (
  input  wire        [7:0]        opcode,
  input  wire signed [31:0]       value,
  input  wire signed [31:0]       activation_parameter,
  input  wire signed [7:0]        lut_data,
  output reg  signed [63:0]       result
);
  import OpenAccelOpcodePkg::*;

  function automatic signed [63:0] round_div(
    input signed [63:0] dividend,
    input signed [63:0] divisor
  );
    reg signed [63:0] magnitude;
    begin
      magnitude = dividend < 0 ? -dividend : dividend;
      round_div = dividend < 0
          ? -((magnitude + divisor / 2) / divisor)
          : ((magnitude + divisor / 2) / divisor);
    end
  endfunction

  always @(*) begin
    result = value;
    case (opcode)
      OP_RELU: result = value < 0 ? 0 : value;
      OP_RELU6: result = value < 0
          ? 0
          : (value > activation_parameter ? activation_parameter : value);
      OP_LEAKY: result = value < 0
          ? round_div(value * activation_parameter, 64'sd128)
          : value;
      OP_HARD_SWISH: result = value <= -48
          ? 0
          : (value >= 48 ? value : round_div(value * (value + 48), 64'sd96));
      OP_GELU, OP_SIGMOID, OP_TANH, OP_SILU: result = lut_data;
      default: result = value;
    endcase
  end
endmodule
/* verilator lint_on WIDTH */
