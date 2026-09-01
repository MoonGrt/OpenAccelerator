// Generate row-major source offsets for static tensor-layout transforms.
module TensorTransformAddressGenerator (
  input  wire [31:0] opcode,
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
  input  wire [31:0] output_index,
  input  wire [1:0]  axis,
  input  wire [1:0]  permutation_0,
  input  wire [1:0]  permutation_1,
  input  wire [1:0]  permutation_2,
  input  wire [1:0]  permutation_3,
  input  wire [31:0] start_0,
  input  wire [31:0] start_1,
  input  wire [31:0] start_2,
  input  wire [31:0] start_3,
  input  wire [31:0] step_0,
  input  wire [31:0] step_1,
  input  wire [31:0] step_2,
  input  wire [31:0] step_3,
  input  wire [31:0] padding_top,
  input  wire [31:0] padding_left,
  input  wire [31:0] scale_rows,
  input  wire [31:0] scale_columns,
  output reg  [31:0] source_offset,
  output reg         use_secondary,
  output reg         source_in_bounds
);
  import OpenAccelOpcodePkg::*;

  integer input0_dimensions [0:3];
  integer input1_dimensions [0:3];
  integer output_coordinates [0:3];
  integer coordinates [0:3];
  integer permutation [0:3];
  integer starts [0:3];
  integer steps [0:3];
  integer primary_offset, secondary_offset, source_row, source_column;
  integer safe_scale_rows, safe_scale_columns, index;
  reg transformed;

  function automatic integer flatten_coordinates(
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
        1: flatten_coordinates = coordinate_0;
        2: flatten_coordinates = coordinate_0 * dimension_1 + coordinate_1;
        3: flatten_coordinates = (coordinate_0 * dimension_1 + coordinate_1) *
                                 dimension_2 + coordinate_2;
        default: flatten_coordinates = ((coordinate_0 * dimension_1 + coordinate_1) *
                                         dimension_2 + coordinate_2) * dimension_3 +
                                        coordinate_3;
      endcase
    end
  endfunction

  always @* begin
    input0_dimensions[0] = input0_dimension_0 == 0 ? 1 : input0_dimension_0;
    input0_dimensions[1] = input0_dimension_1 == 0 ? 1 : input0_dimension_1;
    input0_dimensions[2] = input0_dimension_2 == 0 ? 1 : input0_dimension_2;
    input0_dimensions[3] = input0_dimension_3 == 0 ? 1 : input0_dimension_3;
    input1_dimensions[0] = input1_dimension_0 == 0 ? 1 : input1_dimension_0;
    input1_dimensions[1] = input1_dimension_1 == 0 ? 1 : input1_dimension_1;
    input1_dimensions[2] = input1_dimension_2 == 0 ? 1 : input1_dimension_2;
    input1_dimensions[3] = input1_dimension_3 == 0 ? 1 : input1_dimension_3;
    output_coordinates[0] = output_coordinate_0;
    output_coordinates[1] = output_coordinate_1;
    output_coordinates[2] = output_coordinate_2;
    output_coordinates[3] = output_coordinate_3;
    permutation[0] = {30'd0, permutation_0};
    permutation[1] = {30'd0, permutation_1};
    permutation[2] = {30'd0, permutation_2};
    permutation[3] = {30'd0, permutation_3};
    starts[0] = start_0;
    starts[1] = start_1;
    starts[2] = start_2;
    starts[3] = start_3;
    steps[0] = step_0;
    steps[1] = step_1;
    steps[2] = step_2;
    steps[3] = step_3;
    for (index = 0; index < 4; index = index + 1)
      coordinates[index] = output_coordinates[index];
    safe_scale_rows = scale_rows == 0 ? 1 : scale_rows;
    safe_scale_columns = scale_columns == 0 ? 1 : scale_columns;
    use_secondary = 0;
    source_in_bounds = 1;
    transformed = 1;

    case (opcode)
      OP_PERMUTE: begin
        for (index = 0; index < 4; index = index + 1)
          coordinates[index] = 0;
        for (index = 0; index < 4; index = index + 1)
          if (index < {29'd0, output_rank})
            coordinates[permutation[index]] = output_coordinates[index];
      end
      OP_CONCAT: begin
        use_secondary = output_coordinates[axis] >= input0_dimensions[axis];
        if (use_secondary)
          coordinates[axis] = output_coordinates[axis] - input0_dimensions[axis];
      end
      OP_PAD2D: begin
        source_row = output_coordinates[1] - padding_top;
        source_column = output_coordinates[2] - padding_left;
        source_in_bounds = source_row >= 0 && source_row < input0_dimensions[1] &&
                           source_column >= 0 && source_column < input0_dimensions[2];
        coordinates[1] = source_row;
        coordinates[2] = source_column;
      end
      OP_SLICE: begin
        for (index = 0; index < 4; index = index + 1)
          coordinates[index] = starts[index] + output_coordinates[index] * steps[index];
      end
      OP_RESIZE: begin
        coordinates[1] = output_coordinates[1] / safe_scale_rows;
        coordinates[2] = output_coordinates[2] / safe_scale_columns;
      end
      default: transformed = 0;
    endcase

    primary_offset = flatten_coordinates(
        {29'd0, input0_rank}, input0_dimensions[1], input0_dimensions[2], input0_dimensions[3],
        coordinates[0], coordinates[1], coordinates[2], coordinates[3]);
    secondary_offset = flatten_coordinates(
        {29'd0, input1_rank}, input1_dimensions[1], input1_dimensions[2], input1_dimensions[3],
        coordinates[0], coordinates[1], coordinates[2], coordinates[3]);
    source_offset = transformed
        ? (use_secondary ? secondary_offset : primary_offset)
        : output_index;
  end
endmodule
