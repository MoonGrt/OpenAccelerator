// Combinational arithmetic boundary for one embedding-table element.
// Address generation and parameter-memory access remain in the network scheduler.
module EmbeddingNode (
  input  wire        [7:0]  token_id,
  input  wire        [15:0] vocabulary_size,
  input  wire signed [31:0] table_value,
  output wire                token_error,
  output wire signed [63:0] result
);
  assign token_error = {8'd0, token_id} >= vocabulary_size;
  assign result = token_error ? 64'sd0 : {{32{table_value[31]}}, table_value};
endmodule
