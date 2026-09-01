// Combinational address and bounds core for one Gather output element.
// The scheduler supplies the selected index tensor value and reads source_value
// from the returned row-major source_offset.
module GatherNode (
  input  wire        [31:0] output_index,
  input  wire        [31:0] index_count,
  input  wire        [31:0] axis_dimension,
  input  wire        [31:0] inner_size,
  input  wire signed [31:0] index_value,
  input  wire signed [31:0] source_value,
  output wire        [31:0] index_offset,
  output wire        [31:0] source_offset,
  output wire               index_error,
  output wire signed [63:0] result
);
  wire [31:0] safe_inner = inner_size == 0 ? 32'd1 : inner_size;
  wire [31:0] safe_index_count = index_count == 0 ? 32'd1 : index_count;
  wire [31:0] group_size = safe_index_count * safe_inner;
  wire [31:0] outer_index = output_index / group_size;
  wire [31:0] inner_index = output_index % safe_inner;
  wire [31:0] selected_index = index_value[31:0];
  wire [31:0] source_offset_wide =
      outer_index * axis_dimension * safe_inner + selected_index * safe_inner + inner_index;

  assign index_offset = (output_index / safe_inner) % safe_index_count;
  assign index_error = index_value < 0 || $unsigned(index_value) >= axis_dimension;
  assign source_offset = index_error ? 32'd0 : source_offset_wide;
  assign result = index_error ? 64'sd0 : {{32{source_value[31]}}, source_value};
endmodule
