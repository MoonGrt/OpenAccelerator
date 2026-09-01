// Decode row-major Linear or rank-2/rank-3 MatMul operand addresses.
module MatrixAddressGenerator (
  input  wire        linear,
  input  wire [2:0]  input0_rank,
  input  wire [31:0] input0_dimension_0,
  input  wire [31:0] input0_dimension_1,
  input  wire [31:0] input0_dimension_2,
  input  wire [31:0] input0_dimension_3,
  input  wire [31:0] input1_dimension_0,
  input  wire [31:0] input1_dimension_1,
  input  wire [31:0] input1_dimension_2,
  input  wire [31:0] input1_dimension_3,
  input  wire [2:0]  output_rank,
  input  wire [31:0] output_dimension_0,
  input  wire [31:0] output_dimension_1,
  input  wire [31:0] output_dimension_2,
  input  wire [31:0] output_dimension_3,
  input  wire        transpose_a,
  input  wire        transpose_b,
  input  wire [31:0] output_features,
  input  wire [31:0] output_index,
  input  wire [31:0] inner_index,
  output reg  [31:0] batch_index,
  output reg  [31:0] row_index,
  output reg  [31:0] column_index,
  output reg  [31:0] reduction_length,
  output reg  [31:0] input0_offset,
  output reg  [31:0] input1_offset,
  output reg  [31:0] weight_offset,
  output reg  [31:0] bias_offset
);
  integer input_last_dimension, features, matrix_rows, matrix_columns;
  integer matrix_batch, matrix_row, matrix_column, matrix_reduction;
  integer linear_row, linear_column;

  always @* begin
    case ({29'd0, input0_rank})
      1: input_last_dimension = input0_dimension_0;
      2: input_last_dimension = input0_dimension_1;
      3: input_last_dimension = input0_dimension_2;
      default: input_last_dimension = input0_dimension_3;
    endcase
    if (input_last_dimension == 0)
      input_last_dimension = 1;
    features = output_features == 0 ? 1 : output_features;
    matrix_rows = output_rank == 3 ? output_dimension_1 : output_dimension_0;
    matrix_columns = output_rank == 3 ? output_dimension_2 : output_dimension_1;
    if (matrix_rows == 0)
      matrix_rows = 1;
    if (matrix_columns == 0)
      matrix_columns = 1;

    matrix_batch = output_rank == 3 ? output_index / (matrix_rows * matrix_columns) : 0;
    matrix_row = output_rank == 3
        ? (output_index / matrix_columns) % matrix_rows
        : output_index / matrix_columns;
    matrix_column = output_index % matrix_columns;
    matrix_reduction = output_rank == 3
        ? (transpose_a ? input0_dimension_1 : input0_dimension_2)
        : (transpose_a ? input0_dimension_0 : input0_dimension_1);
    if (matrix_reduction == 0)
      matrix_reduction = 1;
    linear_row = output_index / features;
    linear_column = output_index % features;

    batch_index = linear ? 0 : matrix_batch;
    row_index = linear ? linear_row : matrix_row;
    column_index = linear ? linear_column : matrix_column;
    reduction_length = linear ? input_last_dimension : matrix_reduction;
    input0_offset = linear
        ? linear_row * input_last_dimension + inner_index
        : (output_rank == 3
            ? matrix_batch * input0_dimension_1 * input0_dimension_2 +
              (transpose_a
                  ? inner_index * input0_dimension_2 + matrix_row
                  : matrix_row * input0_dimension_2 + inner_index)
            : (transpose_a
                ? inner_index * input0_dimension_1 + matrix_row
                : matrix_row * input0_dimension_1 + inner_index));
    input1_offset = linear
        ? 0
        : (output_rank == 3
            ? matrix_batch * input1_dimension_1 * input1_dimension_2 +
              (transpose_b
                  ? matrix_column * input1_dimension_2 + inner_index
                  : inner_index * input1_dimension_2 + matrix_column)
            : (transpose_b
                ? matrix_column * input1_dimension_1 + inner_index
                : inner_index * input1_dimension_1 + matrix_column));
    weight_offset = linear_column * input_last_dimension + inner_index;
    bias_offset = linear_column;
  end

  // Rank-2/3 execution does not consume these dimensions directly; retaining
  // them keeps the interface symmetric with the Scala implementations.
  wire _unused_dimensions = &{1'b0, input1_dimension_0, input1_dimension_3,
                              output_dimension_3};
endmodule
