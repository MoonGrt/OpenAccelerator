// Row-major token embedding table with an implicit sequential parameter loader.
//
// The table is loaded once after reset. A legal token request emits exactly
// EMBEDDING_DIM signed elements. The active token and element index remain
// unchanged while the output is backpressured.
module EmbeddingLookup #(
  parameter integer DATA_WIDTH = 8,
  parameter integer TOKEN_WIDTH = 16,
  parameter integer VOCAB_SIZE = 4,
  parameter integer EMBEDDING_DIM = 3,
  parameter integer INDEX_WIDTH = EMBEDDING_DIM <= 1 ? 1 : $clog2(EMBEDDING_DIM)
) (
  input  wire                          clk,
  input  wire                          reset,
  input  wire                          parameter_valid,
  output wire                          parameter_ready,
  input  wire signed [DATA_WIDTH-1:0]  parameter_data,
  output wire                          table_loaded,
  input  wire                          token_valid,
  output wire                          token_ready,
  input  wire        [TOKEN_WIDTH-1:0] token_id,
  output wire                          token_error,
  output wire                          output_valid,
  input  wire                          output_ready,
  output wire signed [DATA_WIDTH-1:0]  output_data,
  output wire        [INDEX_WIDTH-1:0] output_index,
  output wire                          output_last
);
  localparam integer TABLE_ELEMENTS = VOCAB_SIZE * EMBEDDING_DIM;
  localparam integer LOAD_WIDTH = TABLE_ELEMENTS <= 1 ? 1 : $clog2(TABLE_ELEMENTS);
  localparam [TOKEN_WIDTH-1:0] VOCAB_LIMIT = TOKEN_WIDTH'(VOCAB_SIZE);
  localparam [INDEX_WIDTH-1:0] LAST_INDEX = INDEX_WIDTH'(EMBEDDING_DIM - 1);
  localparam [LOAD_WIDTH-1:0] LAST_LOAD = LOAD_WIDTH'(TABLE_ELEMENTS - 1);

  reg signed [DATA_WIDTH-1:0] embedding_memory [0:TABLE_ELEMENTS-1];
  reg [LOAD_WIDTH-1:0] load_index;
  reg loaded;
  reg active;
  reg [LOAD_WIDTH-1:0] active_base;
  reg [INDEX_WIDTH-1:0] active_index;
  wire [LOAD_WIDTH-1:0] lookup_address;

  initial begin
    if (DATA_WIDTH < 1 || TOKEN_WIDTH < 1 || VOCAB_SIZE < 1 || EMBEDDING_DIM < 1)
      $error("EmbeddingLookup parameters must be positive");
  end

  assign parameter_ready = !loaded;
  assign table_loaded = loaded;
  assign token_error = token_valid && (token_id >= VOCAB_LIMIT);
  assign token_ready = loaded && !active && !token_error;
  assign output_valid = active;
  assign output_index = active_index;
  assign output_last = active && (active_index == LAST_INDEX);
  assign lookup_address = active_base + LOAD_WIDTH'(active_index);
  assign output_data = active ? embedding_memory[lookup_address] : '0;

  always @(posedge clk) begin
    if (reset) begin
      load_index <= '0;
      loaded <= 1'b0;
      active <= 1'b0;
      active_base <= '0;
      active_index <= '0;
    end else begin
      if (parameter_valid && parameter_ready) begin
        embedding_memory[load_index] <= parameter_data;
        if (load_index == LAST_LOAD) begin
          load_index <= '0;
          loaded <= 1'b1;
        end else begin
          load_index <= load_index + 1'b1;
        end
      end

      if (token_valid && token_ready) begin
        active <= 1'b1;
        active_base <= LOAD_WIDTH'(token_id * EMBEDDING_DIM);
        active_index <= '0;
      end else if (output_valid && output_ready) begin
        if (output_last) begin
          active <= 1'b0;
          active_index <= '0;
        end else begin
          active_index <= active_index + 1'b1;
        end
      end
    end
  end
endmodule
