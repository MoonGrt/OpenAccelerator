module SystolicPE #(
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

module SystolicArray #(
  parameter ROWS = 4,
  parameter COLS = 4,
  parameter DATA_WIDTH = 8,
  parameter WEIGHT_WIDTH = 8,
  parameter ACCUMULATOR_WIDTH = 32,
  parameter EXPORT_BOUNDARY = 0
) (
  input  wire                                clk,
  input  wire                                reset,
  input  wire                                clear,
  input  wire signed [DATA_WIDTH-1:0]        a_left [0:ROWS-1],
  input  wire                                a_valid [0:ROWS-1],
  input  wire signed [WEIGHT_WIDTH-1:0]      b_top [0:COLS-1],
  input  wire                                b_valid [0:COLS-1],
  output wire signed [DATA_WIDTH-1:0]        a_right [0:ROWS-1],
  output wire                                a_valid_right [0:ROWS-1],
  output wire signed [WEIGHT_WIDTH-1:0]      b_bottom [0:COLS-1],
  output wire                                b_valid_bottom [0:COLS-1],
  output wire signed [ACCUMULATOR_WIDTH-1:0] result [0:ROWS-1][0:COLS-1]
);
  wire signed [DATA_WIDTH-1:0] a_pipe [0:ROWS-1][0:COLS];
  wire a_valid_pipe [0:ROWS-1][0:COLS];
  wire signed [WEIGHT_WIDTH-1:0] b_pipe [0:ROWS][0:COLS-1];
  wire b_valid_pipe [0:ROWS][0:COLS-1];

  genvar row;
  genvar col;
  generate
    for (row = 0; row < ROWS; row = row + 1) begin : boundary_a
      assign a_pipe[row][0] = a_left[row];
      assign a_valid_pipe[row][0] = a_valid[row];
      assign a_right[row] =
        EXPORT_BOUNDARY ? a_pipe[row][COLS] : {DATA_WIDTH{1'b0}};
      assign a_valid_right[row] =
        EXPORT_BOUNDARY ? a_valid_pipe[row][COLS] : 1'b0;
    end
    for (col = 0; col < COLS; col = col + 1) begin : boundary_b
      assign b_pipe[0][col] = b_top[col];
      assign b_valid_pipe[0][col] = b_valid[col];
      assign b_bottom[col] =
        EXPORT_BOUNDARY ? b_pipe[ROWS][col] : {WEIGHT_WIDTH{1'b0}};
      assign b_valid_bottom[col] =
        EXPORT_BOUNDARY ? b_valid_pipe[ROWS][col] : 1'b0;
    end
    for (row = 0; row < ROWS; row = row + 1) begin : pe_row
      for (col = 0; col < COLS; col = col + 1) begin : pe_col
        SystolicPE #(
          .DATA_WIDTH(DATA_WIDTH),
          .WEIGHT_WIDTH(WEIGHT_WIDTH),
          .ACCUMULATOR_WIDTH(ACCUMULATOR_WIDTH)
        ) pe (
          .clk(clk),
          .reset(reset),
          .clear(clear),
          .a_in(a_pipe[row][col]),
          .a_valid_in(a_valid_pipe[row][col]),
          .b_in(b_pipe[row][col]),
          .b_valid_in(b_valid_pipe[row][col]),
          .a_out(a_pipe[row][col+1]),
          .a_valid_out(a_valid_pipe[row][col+1]),
          .b_out(b_pipe[row+1][col]),
          .b_valid_out(b_valid_pipe[row+1][col]),
          .accumulator(result[row][col])
        );
      end
    end
  endgenerate
endmodule
