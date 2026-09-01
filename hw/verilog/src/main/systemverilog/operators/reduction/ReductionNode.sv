// Bit-exact sum/mean/maximum datapath used by network mappings.
/* verilator lint_off WIDTH */
module ReductionNode (
  input  wire        [7:0]  opcode,
  input  wire signed [31:0] sample,
  input  wire signed [63:0] accumulator,
  input  wire               first,
  input  wire signed [63:0] divisor,
  output reg  signed [63:0] next_value,
  output reg  signed [63:0] result
);
  import OpenAccelOpcodePkg::*;

  function automatic signed [63:0] round_div(
    input signed [63:0] dividend,
    input signed [63:0] divisor_value
  );
    reg signed [63:0] magnitude;
    begin
      magnitude = dividend < 0 ? -dividend : dividend;
      round_div = dividend < 0
          ? -((magnitude + divisor_value / 2) / divisor_value)
          : ((magnitude + divisor_value / 2) / divisor_value);
    end
  endfunction

  always @(*) begin
    if (opcode == OP_REDUCE_MAX)
      next_value = first || sample > accumulator ? sample : accumulator;
    else
      next_value = accumulator + sample;

    result = opcode == OP_GLOBAL_AVG || opcode == OP_REDUCE_MEAN
        ? round_div(next_value, divisor)
        : next_value;
  end
endmodule
/* verilator lint_on WIDTH */
