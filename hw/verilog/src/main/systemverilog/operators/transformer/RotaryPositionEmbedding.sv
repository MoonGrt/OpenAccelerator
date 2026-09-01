// Pair-wise rotary position embedding (RoPE) for signed fixed-point tensors.
//
// Data uses the caller-selected signed format (the network path uses int8 Q4).
// Cosine and sine use signed Q1.14 by default. One accepted even/odd pair
// produces one rotated pair. The output register provides a one-entry elastic
// buffer, so payload stays stable while output_ready is low.
module RotaryPositionEmbedding #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32,
  parameter integer COEFF_WIDTH = 16,
  parameter integer COEFF_FRACTION_BITS = 14
) (
  input  wire                          clk,
  input  wire                          reset,
  input  wire                          input_valid,
  output wire                          input_ready,
  input  wire signed [DATA_WIDTH-1:0]  input_even,
  input  wire signed [DATA_WIDTH-1:0]  input_odd,
  input  wire signed [COEFF_WIDTH-1:0] input_cos,
  input  wire signed [COEFF_WIDTH-1:0] input_sin,
  output wire                          output_valid,
  input  wire                          output_ready,
  output wire signed [DATA_WIDTH-1:0]  output_even,
  output wire signed [DATA_WIDTH-1:0]  output_odd
);
  localparam integer PRODUCT_WIDTH = DATA_WIDTH + COEFF_WIDTH;
  reg output_valid_reg;
  reg signed [DATA_WIDTH-1:0] output_even_reg;
  reg signed [DATA_WIDTH-1:0] output_odd_reg;
  wire signed [DATA_WIDTH-1:0] rotated_even;
  wire signed [DATA_WIDTH-1:0] rotated_odd;

  RotaryNode #(
      .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH),
      .COEFF_WIDTH(COEFF_WIDTH), .COEFF_FRACTION_BITS(COEFF_FRACTION_BITS)
  ) core (
      .input_even(input_even), .input_odd(input_odd),
      .input_cos(input_cos), .input_sin(input_sin),
      .output_even(rotated_even), .output_odd(rotated_odd)
  );

  assign input_ready = !output_valid_reg || output_ready;
  assign output_valid = output_valid_reg;
  assign output_even = output_even_reg;
  assign output_odd = output_odd_reg;

  initial begin
    if (DATA_WIDTH < 4 || DATA_WIDTH > 16)
      $error("RotaryPositionEmbedding requires 4 <= DATA_WIDTH <= 16");
    if (COEFF_WIDTH < 2 || COEFF_FRACTION_BITS < 1 ||
        COEFF_FRACTION_BITS >= COEFF_WIDTH)
      $error("RotaryPositionEmbedding coefficient format is invalid");
    if (ACC_WIDTH < PRODUCT_WIDTH + 1 || ACC_WIDTH > 64)
      $error("RotaryPositionEmbedding accumulator width is insufficient");
  end

  always @(posedge clk) begin
    if (reset) begin
      output_valid_reg <= 1'b0;
      output_even_reg <= 0;
      output_odd_reg <= 0;
    end else if (input_ready) begin
      output_valid_reg <= input_valid;
      if (input_valid) begin
        output_even_reg <= rotated_even;
        output_odd_reg <= rotated_odd;
      end
    end
  end
endmodule
