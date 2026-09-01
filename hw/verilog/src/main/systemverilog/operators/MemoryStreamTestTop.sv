// Local-memory and stream-control family used by the component test.
module MemoryStreamTestTop (
  input  wire              clk,
  input  wire              reset,
  input  wire              window_input_valid,
  output wire              window_input_ready,
  input  wire signed [7:0] window_input_data,
  output wire              window_output_valid,
  input  wire              window_output_ready,
  output wire signed [7:0] window_0,
  output wire signed [7:0] window_1,
  output wire signed [7:0] window_2,
  output wire signed [7:0] window_3,
  output wire signed [7:0] window_4,
  output wire signed [7:0] window_5,
  output wire signed [7:0] window_6,
  output wire signed [7:0] window_7,
  output wire signed [7:0] window_8,
  input  wire              fifo_input_valid,
  output wire              fifo_input_ready,
  input  wire signed [7:0] fifo_input_data,
  output wire              fifo_output_valid,
  input  wire              fifo_output_ready,
  output wire signed [7:0] fifo_output_data,
  input  wire        [2:0] arbiter_input_valid,
  output wire        [2:0] arbiter_input_ready,
  input  wire       [23:0] arbiter_input_data,
  output wire              arbiter_output_valid,
  input  wire              arbiter_output_ready,
  output wire        [7:0] arbiter_output_data,
  output wire        [1:0] arbiter_output_index,
  input  wire              tensor_clear,
  input  wire        [3:0] tensor_write_valid,
  output wire        [3:0] tensor_write_ready,
  input  wire       [15:0] tensor_write_address,
  input  wire       [31:0] tensor_write_data,
  output wire              tensor_write_conflict,
  input  wire        [7:0] tensor_read_address,
  output wire       [15:0] tensor_read_data,
  output wire              tensor_transaction_valid,
  input  wire              reference_write_valid,
  output wire              reference_write_ready,
  input  wire        [1:0] reference_write_address,
  input  wire signed [7:0] reference_write_data,
  input  wire        [5:0] reference_read_address,
  output wire signed [23:0] reference_read_data,
  output wire        [2:0] reference_consumer_valid,
  input  wire        [2:0] reference_consumer_release,
  input  wire              embedding_parameter_valid,
  output wire              embedding_parameter_ready,
  input  wire signed [7:0] embedding_parameter_data,
  output wire              embedding_table_loaded,
  input  wire              embedding_token_valid,
  output wire              embedding_token_ready,
  input  wire       [15:0] embedding_token_id,
  output wire              embedding_token_error,
  output wire              embedding_output_valid,
  input  wire              embedding_output_ready,
  output wire signed [7:0] embedding_output_data,
  output wire        [1:0] embedding_output_index,
  output wire              embedding_output_last,
  input  wire              kv_clear,
  input  wire              kv_append_valid,
  output wire              kv_append_ready,
  input  wire signed [7:0] kv_append_key,
  input  wire signed [7:0] kv_append_value,
  output wire        [2:0] kv_visible_tokens,
  output wire              kv_full,
  input  wire              kv_read_valid,
  output wire              kv_read_ready,
  input  wire              kv_read_is_value,
  input  wire        [1:0] kv_read_token,
  input  wire        [1:0] kv_read_element,
  output wire              kv_read_error,
  output wire              kv_response_valid,
  input  wire              kv_response_ready,
  output wire signed [7:0] kv_response_data
);
  wire [71:0] window_data;
  TensorWindowBuffer #(
    .IMAGE_WIDTH(5), .IMAGE_HEIGHT(4), .KERNEL_SIZE(3), .STRIDE(1)
  ) window_buffer (
    .clk(clk), .reset(reset),
    .input_valid(window_input_valid), .input_ready(window_input_ready),
    .input_data(window_input_data),
    .output_valid(window_output_valid), .output_ready(window_output_ready),
    .output_window(window_data)
  );
  assign window_0 = window_data[7:0];
  assign window_1 = window_data[15:8];
  assign window_2 = window_data[23:16];
  assign window_3 = window_data[31:24];
  assign window_4 = window_data[39:32];
  assign window_5 = window_data[47:40];
  assign window_6 = window_data[55:48];
  assign window_7 = window_data[63:56];
  assign window_8 = window_data[71:64];

  StreamFIFO #(.DEPTH(4)) stream_fifo (
    .clk(clk), .reset(reset),
    .input_valid(fifo_input_valid), .input_ready(fifo_input_ready),
    .input_data(fifo_input_data), .output_valid(fifo_output_valid),
    .output_ready(fifo_output_ready), .output_data(fifo_output_data)
  );

  RoundRobinArbiter #(.DATA_WIDTH(8), .INPUTS(3)) round_robin_arbiter (
    .clk(clk), .reset(reset),
    .input_valid(arbiter_input_valid), .input_ready(arbiter_input_ready),
    .input_data(arbiter_input_data), .output_valid(arbiter_output_valid),
    .output_ready(arbiter_output_ready), .output_data(arbiter_output_data),
    .output_index(arbiter_output_index)
  );

  TensorBuffer #(
    .DATA_WIDTH(8), .ELEMENTS(16), .READ_PORTS(2), .WRITE_PORTS(4), .BANKS(4)
  ) tensor_buffer (
    .clk(clk), .reset(reset), .clear(tensor_clear),
    .write_valid(tensor_write_valid), .write_ready(tensor_write_ready),
    .write_address(tensor_write_address), .write_data(tensor_write_data),
    .write_conflict(tensor_write_conflict),
    .read_address(tensor_read_address), .read_data(tensor_read_data),
    .transaction_valid(tensor_transaction_valid)
  );

  ReferenceCountBuffer #(.DATA_WIDTH(8), .ELEMENTS(4), .CONSUMERS(3)) reference_buffer (
    .clk(clk), .reset(reset),
    .write_valid(reference_write_valid), .write_ready(reference_write_ready),
    .write_address(reference_write_address), .write_data(reference_write_data),
    .read_address(reference_read_address), .read_data(reference_read_data),
    .consumer_valid(reference_consumer_valid),
    .consumer_release(reference_consumer_release)
  );

  EmbeddingLookup #(.DATA_WIDTH(8), .TOKEN_WIDTH(16), .VOCAB_SIZE(4), .EMBEDDING_DIM(3))
      embedding_lookup (
    .clk(clk), .reset(reset),
    .parameter_valid(embedding_parameter_valid),
    .parameter_ready(embedding_parameter_ready),
    .parameter_data(embedding_parameter_data), .table_loaded(embedding_table_loaded),
    .token_valid(embedding_token_valid), .token_ready(embedding_token_ready),
    .token_id(embedding_token_id), .token_error(embedding_token_error),
    .output_valid(embedding_output_valid), .output_ready(embedding_output_ready),
    .output_data(embedding_output_data), .output_index(embedding_output_index),
    .output_last(embedding_output_last)
  );

  KvTensorBuffer #(.DATA_WIDTH(8), .MAX_TOKENS(4), .ELEMENTS_PER_TOKEN(3)) kv_buffer (
    .clk(clk), .reset(reset), .clear(kv_clear),
    .append_valid(kv_append_valid), .append_ready(kv_append_ready),
    .append_key(kv_append_key), .append_value(kv_append_value),
    .visible_tokens(kv_visible_tokens), .full(kv_full),
    .read_valid(kv_read_valid), .read_ready(kv_read_ready),
    .read_is_value(kv_read_is_value), .read_token(kv_read_token),
    .read_element(kv_read_element), .read_error(kv_read_error),
    .response_valid(kv_response_valid), .response_ready(kv_response_ready),
    .response_data(kv_response_data)
  );
endmodule
