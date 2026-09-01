// Map one output coordinate to two NumPy-compatible broadcast source offsets.
// Input dimensions align to the trailing output dimensions; a size-one input
// dimension always selects coordinate zero.
module BroadcastAddressGenerator (
  input  wire [2:0]  input0_rank,
  input  wire [31:0] input0_dimension_0,
  input  wire [31:0] input0_dimension_1,
  input  wire [31:0] input0_dimension_2,
  input  wire [31:0] input0_dimension_3,
  input  wire [2:0]  input1_rank,
  input  wire [31:0] input1_dimension_0,
  input  wire [31:0] input1_dimension_1,
  input  wire [31:0] input1_dimension_2,
  input  wire [31:0] input1_dimension_3,
  input  wire [2:0]  output_rank,
  input  wire [31:0] output_coordinate_0,
  input  wire [31:0] output_coordinate_1,
  input  wire [31:0] output_coordinate_2,
  input  wire [31:0] output_coordinate_3,
  output reg  [31:0] input0_offset,
  output reg  [31:0] input1_offset
);
  integer dimensions0 [0:3];
  integer dimensions1 [0:3];
  integer output_coordinates [0:3];
  integer coordinates0 [0:3];
  integer coordinates1 [0:3];
  integer input_axis0, input_axis1, output_axis;

  function automatic integer flatten(
    input integer rank,
    input integer dimension_1,
    input integer dimension_2,
    input integer dimension_3,
    input integer coordinate_0,
    input integer coordinate_1,
    input integer coordinate_2,
    input integer coordinate_3
  );
    begin
      case (rank)
        1: flatten = coordinate_0;
        2: flatten = coordinate_0 * dimension_1 + coordinate_1;
        3: flatten = (coordinate_0 * dimension_1 + coordinate_1) * dimension_2 + coordinate_2;
        default: flatten = ((coordinate_0 * dimension_1 + coordinate_1) * dimension_2 +
                            coordinate_2) * dimension_3 + coordinate_3;
      endcase
    end
  endfunction

  always @(*) begin
    dimensions0[0] = input0_dimension_0; dimensions0[1] = input0_dimension_1;
    dimensions0[2] = input0_dimension_2; dimensions0[3] = input0_dimension_3;
    dimensions1[0] = input1_dimension_0; dimensions1[1] = input1_dimension_1;
    dimensions1[2] = input1_dimension_2; dimensions1[3] = input1_dimension_3;
    output_coordinates[0] = output_coordinate_0;
    output_coordinates[1] = output_coordinate_1;
    output_coordinates[2] = output_coordinate_2;
    output_coordinates[3] = output_coordinate_3;
    for (output_axis = 0; output_axis < 4; output_axis = output_axis + 1) begin
      coordinates0[output_axis] = 0;
      coordinates1[output_axis] = 0;
    end
    for (output_axis = 0; output_axis < 4; output_axis = output_axis + 1) begin
      input_axis0 = output_axis - ({29'd0, output_rank} - {29'd0, input0_rank});
      input_axis1 = output_axis - ({29'd0, output_rank} - {29'd0, input1_rank});
      if (output_axis < {29'd0, output_rank} && input_axis0 >= 0 &&
          input_axis0 < {29'd0, input0_rank} && dimensions0[input_axis0] != 1)
        coordinates0[input_axis0] = output_coordinates[output_axis];
      if (output_axis < {29'd0, output_rank} && input_axis1 >= 0 &&
          input_axis1 < {29'd0, input1_rank} && dimensions1[input_axis1] != 1)
        coordinates1[input_axis1] = output_coordinates[output_axis];
    end
    input0_offset = flatten({29'd0, input0_rank}, dimensions0[1], dimensions0[2], dimensions0[3],
                            coordinates0[0], coordinates0[1], coordinates0[2], coordinates0[3]);
    input1_offset = flatten({29'd0, input1_rank}, dimensions1[1], dimensions1[2], dimensions1[3],
                            coordinates1[0], coordinates1[1], coordinates1[2], coordinates1[3]);
  end
endmodule
