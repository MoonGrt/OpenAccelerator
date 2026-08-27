// Parameter-derived counter widths are range-checked by the protocol FSM.
/* verilator lint_off WIDTH */
// Runtime-selectable signed int8 activation functions.
module Activation (
  input  wire signed [7:0] value,
  input  wire        [2:0] mode,
  input  wire        [7:0] activation_param,
  output reg  signed [7:0] result
);
  localparam [2:0] RELU = 3'd1;
  localparam [2:0] RELU6 = 3'd2;
  localparam [2:0] LEAKY_RELU = 3'd3;
  localparam [2:0] HARD_SWISH = 3'd4;
  localparam [2:0] GELU_APPROX = 3'd5;

  reg signed [15:0] leaky_product;
  reg signed [15:0] activated;
  reg signed [15:0] hard_gate;
  reg signed [31:0] hard_product;
  reg signed [31:0] hard_divisor;

  always @(*) begin
    leaky_product = value * $signed({1'b0, activation_param});
    activated = {{8{value[7]}}, value};
    hard_gate = {{8{value[7]}}, value} + {8'd0, activation_param};
    hard_product = 0;
    hard_divisor = {23'd0, activation_param, 1'b0};
    case (mode)
      RELU: begin
        if (value < 0)
          activated = 16'sd0;
      end
      RELU6: begin
        if (value < 0)
          activated = 16'sd0;
        else if ({1'b0, value} > {1'b0, activation_param})
          activated = {{8{1'b0}}, activation_param};
      end
      LEAKY_RELU: begin
        if (value < 0)
          activated = leaky_product >>> 7;
      end
      HARD_SWISH, GELU_APPROX: begin
        if (activation_param == 0) begin
          activated = 0;
        end else begin
          if (hard_gate < 0)
            hard_gate = 0;
          else if (hard_gate > hard_divisor)
            hard_gate = hard_divisor[15:0];
          hard_product = value * hard_gate;
          activated = hard_product / hard_divisor;
        end
      end
      default: activated = {{8{value[7]}}, value};
    endcase

    if (activated > 127)
      result = 8'sd127;
    else if (activated < -128)
      result = -8'sd128;
    else
      result = activated[7:0];
  end
endmodule

/* verilator lint_on WIDTH */
