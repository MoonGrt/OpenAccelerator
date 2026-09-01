// Address generation shared by iterative convolution and pooling engines.
// Returned addresses are offsets relative to tensor/parameter base addresses.
module SpatialWindowAddressGenerator (
  input  wire        convolution,
  input  wire [31:0] input_channels,
  input  wire [31:0] input_rows,
  input  wire [31:0] input_columns,
  input  wire [31:0] output_channels,
  input  wire [31:0] output_rows,
  input  wire [31:0] output_columns,
  input  wire [31:0] kernel_rows,
  input  wire [31:0] kernel_columns,
  input  wire [31:0] stride_rows,
  input  wire [31:0] stride_columns,
  input  wire [31:0] dilation_rows,
  input  wire [31:0] dilation_columns,
  input  wire [31:0] padding_rows,
  input  wire [31:0] padding_columns,
  input  wire [31:0] groups,
  input  wire [31:0] output_index,
  input  wire [31:0] inner_index,
  output reg  [31:0] input_offset,
  output reg  [31:0] weight_offset,
  output reg  [31:0] output_channel,
  output reg  [31:0] reduction_length,
  output reg         in_bounds
);
  integer safe_groups, safe_kernel_rows, safe_kernel_columns;
  integer safe_output_rows, safe_output_columns;
  integer group_input_channels, group_output_channels;
  integer taps, output_plane, output_row, output_column;
  integer local_channel, input_channel, kernel_row, kernel_column;
  integer source_row, source_column, row_dilation, column_dilation;

  always @* begin
    safe_groups = groups == 0 ? 1 : groups;
    safe_kernel_rows = kernel_rows == 0 ? 1 : kernel_rows;
    safe_kernel_columns = kernel_columns == 0 ? 1 : kernel_columns;
    safe_output_rows = output_rows == 0 ? 1 : output_rows;
    safe_output_columns = output_columns == 0 ? 1 : output_columns;
    group_input_channels = input_channels / safe_groups;
    group_output_channels = output_channels / safe_groups;
    if (group_output_channels == 0)
      group_output_channels = 1;
    taps = safe_kernel_rows * safe_kernel_columns;
    reduction_length = convolution ? group_input_channels * taps : taps;
    output_plane = safe_output_rows * safe_output_columns;
    output_channel = output_index / output_plane;
    output_row = (output_index / safe_output_columns) % safe_output_rows;
    output_column = output_index % safe_output_columns;
    local_channel = convolution ? inner_index / taps : 0;
    kernel_row = (inner_index / safe_kernel_columns) % safe_kernel_rows;
    kernel_column = inner_index % safe_kernel_columns;
    input_channel = convolution
        ? (output_channel / group_output_channels) * group_input_channels + local_channel
        : output_channel;
    row_dilation = convolution ? dilation_rows : 1;
    column_dilation = convolution ? dilation_columns : 1;
    source_row = output_row * stride_rows + kernel_row * row_dilation - padding_rows;
    source_column = output_column * stride_columns +
                    kernel_column * column_dilation - padding_columns;
    in_bounds = source_row >= 0 && source_row < input_rows &&
                source_column >= 0 && source_column < input_columns;
    input_offset = in_bounds
        ? input_channel * input_rows * input_columns + source_row * input_columns + source_column
        : 0;
    weight_offset = output_channel * group_input_channels * taps + inner_index;
  end
endmodule
