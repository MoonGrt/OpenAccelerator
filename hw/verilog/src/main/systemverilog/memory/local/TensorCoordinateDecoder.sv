// Convert a row-major linear tensor index into rank-1 to rank-4 coordinates.
// Dimensions beyond rank are ignored and their coordinates remain zero.
module TensorCoordinateDecoder (
  input  wire [2:0]  rank,
  input  wire [31:0] dimension_1,
  input  wire [31:0] dimension_2,
  input  wire [31:0] dimension_3,
  input  wire [31:0] linear_index,
  output reg  [31:0] coordinate_0,
  output reg  [31:0] coordinate_1,
  output reg  [31:0] coordinate_2,
  output reg  [31:0] coordinate_3
);
  always @* begin
    coordinate_0 = 0;
    coordinate_1 = 0;
    coordinate_2 = 0;
    coordinate_3 = 0;
    case (rank)
      1: coordinate_0 = linear_index;
      2: begin
        coordinate_0 = linear_index / dimension_1;
        coordinate_1 = linear_index % dimension_1;
      end
      3: begin
        coordinate_0 = linear_index / (dimension_1 * dimension_2);
        coordinate_1 = (linear_index / dimension_2) % dimension_1;
        coordinate_2 = linear_index % dimension_2;
      end
      4: begin
        coordinate_0 = linear_index / (dimension_1 * dimension_2 * dimension_3);
        coordinate_1 = (linear_index / (dimension_2 * dimension_3)) % dimension_1;
        coordinate_2 = (linear_index / dimension_3) % dimension_2;
        coordinate_3 = linear_index % dimension_3;
      end
      default: begin end
    endcase
  end
endmodule
