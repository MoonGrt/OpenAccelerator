// Zero-safe boundary and next-value logic shared by executor phases.
module ExecutionCounter (
  input  wire [31:0] output_index,
  input  wire [31:0] inner_index,
  input  wire [31:0] output_limit,
  input  wire [31:0] inner_limit,
  input  wire [31:0] row_length,
  output wire        output_last,
  output wire        inner_last,
  output wire        row_last,
  output wire [31:0] next_output,
  output wire [31:0] next_inner
);
  wire [31:0] safe_output_limit = output_limit == 0 ? 1 : output_limit;
  wire [31:0] safe_inner_limit = inner_limit == 0 ? 1 : inner_limit;
  wire [31:0] safe_row_length = row_length == 0 ? 1 : row_length;

  assign output_last = output_index == safe_output_limit - 1;
  assign inner_last = inner_index == safe_inner_limit - 1;
  assign row_last = output_index % safe_row_length == safe_row_length - 1;
  assign next_output = output_last ? 0 : output_index + 1;
  assign next_inner = inner_last ? 0 : inner_index + 1;
endmodule
