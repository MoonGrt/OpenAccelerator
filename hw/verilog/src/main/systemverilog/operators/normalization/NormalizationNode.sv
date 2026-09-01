// Bit-exact arithmetic shared by BatchNorm and integer LayerNorm scheduling.
/* verilator lint_off WIDTH */
module NormalizationNode (
  input  wire        [7:0]  opcode,
  input  wire signed [31:0] sample,
  input  wire signed [63:0] accumulator,
  input  wire signed [63:0] mean,
  input  wire        [31:0] denominator,
  input  wire signed [31:0] multiplier,
  input  wire signed [31:0] bias,
  input  wire        [5:0]  shift,
  input  wire signed [31:0] gamma,
  input  wire signed [31:0] beta,
  output wire signed [63:0] sum_next,
  output wire signed [63:0] variance_next,
  output reg  signed [63:0] result
);
  import OpenAccelOpcodePkg::*;
  wire signed [63:0] difference = sample - mean;
  wire signed [63:0] normalized = difference * 16 / $signed({1'b0, denominator});

  function automatic signed [63:0] round_div(
    input signed [63:0] value, input signed [63:0] divisor
  );
    reg signed [63:0] magnitude;
    begin
      magnitude = value < 0 ? -value : value;
      round_div = value < 0 ? -((magnitude + divisor / 2) / divisor)
                            : ((magnitude + divisor / 2) / divisor);
    end
  endfunction

  assign sum_next = accumulator + sample;
  assign variance_next = accumulator + difference * difference;
  always @(*) begin
    case (opcode)
      OP_BATCH_NORM: result = round_div(sample * multiplier + bias, 64'sd1 <<< shift);
      OP_AFFINE_LAYER_NORM: result = round_div(normalized * gamma, 64'sd64) + beta;
      OP_RMS_NORM: result = round_div(normalized * gamma, 64'sd64);
      default: result = normalized;
    endcase
  end
endmodule
/* verilator lint_on WIDTH */
