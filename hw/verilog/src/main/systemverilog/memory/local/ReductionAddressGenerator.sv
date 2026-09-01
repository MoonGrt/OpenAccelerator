// Generate row-major source offsets for GAP and arbitrary-axis reductions.
// General reductions reinsert inner_index at axis before flattening.
module ReductionAddressGenerator (
  input  wire        global_average,
  input  wire [2:0]  input_rank,
  input  wire [31:0] dimension_0,
  input  wire [31:0] dimension_1,
  input  wire [31:0] dimension_2,
  input  wire [31:0] dimension_3,
  input  wire [1:0]  axis,
  input  wire [31:0] output_coordinate_0,
  input  wire [31:0] output_coordinate_1,
  input  wire [31:0] output_coordinate_2,
  input  wire [31:0] output_coordinate_3,
  input  wire [31:0] output_index,
  input  wire [31:0] inner_index,
  output reg  [31:0] reduction_length,
  output reg  [31:0] input_offset
);
  integer dimensions [0:3];
  integer output_coordinates [0:3];
  integer source_coordinates [0:3];
  integer flattened, general_length, spatial_length, index;

  always @* begin
    dimensions[0] = dimension_0 == 0 ? 1 : dimension_0;
    dimensions[1] = dimension_1 == 0 ? 1 : dimension_1;
    dimensions[2] = dimension_2 == 0 ? 1 : dimension_2;
    dimensions[3] = dimension_3 == 0 ? 1 : dimension_3;
    output_coordinates[0] = output_coordinate_0;
    output_coordinates[1] = output_coordinate_1;
    output_coordinates[2] = output_coordinate_2;
    output_coordinates[3] = output_coordinate_3;

    for (index = 0; index < 4; index = index + 1) begin
      if (index < {30'd0, axis})
        source_coordinates[index] = output_coordinates[index];
      else if (index == {30'd0, axis})
        source_coordinates[index] = inner_index;
      else if (index == 0)
        source_coordinates[index] = 0;
      else
        source_coordinates[index] = output_coordinates[index - 1];
    end

    case (input_rank)
      1: flattened = source_coordinates[0];
      2: flattened = source_coordinates[0] * dimensions[1] + source_coordinates[1];
      3: flattened = (source_coordinates[0] * dimensions[1] + source_coordinates[1]) *
                     dimensions[2] + source_coordinates[2];
      default: flattened = ((source_coordinates[0] * dimensions[1] + source_coordinates[1]) *
                             dimensions[2] + source_coordinates[2]) * dimensions[3] +
                            source_coordinates[3];
    endcase

    case (axis)
      0: general_length = dimensions[0];
      1: general_length = dimensions[1];
      2: general_length = dimensions[2];
      default: general_length = dimensions[3];
    endcase
    spatial_length = dimensions[1] * dimensions[2];
    reduction_length = global_average ? spatial_length : general_length;
    input_offset = global_average
        ? output_index * spatial_length + inner_index
        : flattened;
  end
endmodule
