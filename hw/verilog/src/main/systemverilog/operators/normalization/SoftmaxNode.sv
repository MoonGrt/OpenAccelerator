// One arithmetic step for the three-pass row Softmax scheduler.
/* verilator lint_off WIDTH */
module SoftmaxNode (
  input  wire signed [31:0] sample,
  input  wire signed [31:0] row_maximum,
  input  wire               first,
  input  wire               enabled,
  input  wire        [15:0] exponential,
  input  wire        [63:0] exponential_sum,
  output wire signed [31:0] maximum_next,
  output wire        [63:0] sum_next,
  output wire signed [31:0] probability
);
  wire [63:0] denominator = exponential_sum == 0 ? 64'd1 : exponential_sum;
  wire [63:0] quotient = (exponential * 128 + denominator / 2) / denominator;
  assign maximum_next = first
      ? (enabled ? sample : -32'sd128)
      : (enabled && sample > row_maximum ? sample : row_maximum);
  assign sum_next = exponential_sum + (enabled ? exponential : 0);
  assign probability = !enabled || exponential_sum == 0
      ? 32'sd0 : (quotient > 127 ? 32'sd127 : $signed(quotient[31:0]));
endmodule
/* verilator lint_on WIDTH */
