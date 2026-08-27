module SystolicPe #(
  parameter DATA_WIDTH = 8,
  parameter WEIGHT_WIDTH = 8,
  parameter ACCUMULATOR_WIDTH = 32
) (
  input  wire                                clk,
  input  wire                                reset,
  input  wire                                clear,
  input  wire signed [DATA_WIDTH-1:0]        a_in,
  input  wire                                a_valid_in,
  input  wire signed [WEIGHT_WIDTH-1:0]      b_in,
  input  wire                                b_valid_in,
  output reg  signed [DATA_WIDTH-1:0]        a_out,
  output reg                                 a_valid_out,
  output reg  signed [WEIGHT_WIDTH-1:0]      b_out,
  output reg                                 b_valid_out,
  output reg  signed [ACCUMULATOR_WIDTH-1:0] accumulator
);
  wire signed [DATA_WIDTH+WEIGHT_WIDTH-1:0] product = a_in * b_in;
  wire signed [ACCUMULATOR_WIDTH-1:0] product_extended =
    {{(ACCUMULATOR_WIDTH-DATA_WIDTH-WEIGHT_WIDTH){
      product[DATA_WIDTH+WEIGHT_WIDTH-1]}}, product};

  always @(posedge clk) begin
    if (reset || clear) begin
      a_out <= 0;
      a_valid_out <= 0;
      b_out <= 0;
      b_valid_out <= 0;
      accumulator <= 0;
    end else begin
      a_out <= a_in;
      a_valid_out <= a_valid_in;
      b_out <= b_in;
      b_valid_out <= b_valid_in;
      if (a_valid_in && b_valid_in)
        accumulator <= accumulator + product_extended;
    end
  end
endmodule
