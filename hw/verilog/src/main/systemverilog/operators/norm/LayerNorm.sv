// Parameter-derived counter widths are range-checked by the protocol FSM.
/* verilator lint_off WIDTH */
// Fixed-length integer LayerNorm without affine gamma/beta.
module LayerNorm #(
  parameter integer ELEMENTS = 4,
  parameter integer OUTPUT_SCALE = 32
) (
  input  wire              clk,
  input  wire              reset,
  input  wire              input_valid,
  output wire              input_ready,
  input  wire signed [7:0] input_data,
  output wire              output_valid,
  input  wire              output_ready,
  output reg  signed [7:0] output_data
);
  localparam integer INDEX_WIDTH = ELEMENTS <= 1 ? 1 : $clog2(ELEMENTS);
  localparam [1:0] STATE_LOAD = 2'd0;
  localparam [1:0] STATE_VARIANCE = 2'd1;
  localparam [1:0] STATE_OUTPUT = 2'd2;
  reg [1:0] state;
  reg signed [7:0] memory [0:ELEMENTS-1];
  reg [INDEX_WIDTH-1:0] index;
  reg signed [31:0] sum;
  reg signed [31:0] mean;
  reg [31:0] variance_sum;
  reg [15:0] denominator;
  reg signed [31:0] sum_next;
  reg signed [31:0] difference;
  reg [31:0] square;
  reg [31:0] variance_next;
  reg signed [31:0] normalized;
  reg [31:0] variance;

  function automatic [15:0] integer_sqrt(input [31:0] value);
    integer bit_index;
    reg [15:0] root;
    reg [15:0] trial;
    reg [31:0] trial_square;
    begin
      root = 0;
      for (bit_index = 15; bit_index >= 0; bit_index = bit_index - 1) begin
        trial = root | (16'd1 << bit_index);
        trial_square = trial * trial;
        if (trial_square <= value)
          root = trial;
      end
      integer_sqrt = root;
    end
  endfunction

  initial begin
    if (ELEMENTS < 1 || OUTPUT_SCALE < 1)
      $error("LayerNorm parameters must be positive");
  end

  assign input_ready = state == STATE_LOAD;
  assign output_valid = state == STATE_OUTPUT;

  always @(*) begin
    sum_next = sum + {{24{input_data[7]}}, input_data};
    difference = {{24{memory[index][7]}}, memory[index]} - mean;
    square = difference * difference;
    variance_next = variance_sum + square;
    variance = variance_next / ELEMENTS;
    normalized = difference * OUTPUT_SCALE / $signed({1'b0, denominator});
    if (normalized > 127)
      output_data = 8'sd127;
    else if (normalized < -128)
      output_data = -8'sd128;
    else
      output_data = normalized[7:0];
  end

  always @(posedge clk) begin
    if (reset) begin
      state <= STATE_LOAD;
      index <= 0;
      sum <= 0;
      mean <= 0;
      variance_sum <= 0;
      denominator <= 1;
    end else begin
      case (state)
        STATE_LOAD: if (input_valid && input_ready) begin
          memory[index] <= input_data;
          if (index == ELEMENTS - 1) begin
            mean <= sum_next / ELEMENTS;
            sum <= 0;
            index <= 0;
            variance_sum <= 0;
            state <= STATE_VARIANCE;
          end else begin
            sum <= sum_next;
            index <= index + 1'b1;
          end
        end
        STATE_VARIANCE: begin
          if (index == ELEMENTS - 1) begin
            denominator <= integer_sqrt(variance) == 0 ? 1 : integer_sqrt(variance);
            variance_sum <= 0;
            index <= 0;
            state <= STATE_OUTPUT;
          end else begin
            variance_sum <= variance_next;
            index <= index + 1'b1;
          end
        end
        STATE_OUTPUT: if (output_valid && output_ready) begin
          if (index == ELEMENTS - 1) begin
            index <= 0;
            state <= STATE_LOAD;
          end else begin
            index <= index + 1'b1;
          end
        end
        default: state <= STATE_LOAD;
      endcase
    end
  end
endmodule

/* verilator lint_on WIDTH */
