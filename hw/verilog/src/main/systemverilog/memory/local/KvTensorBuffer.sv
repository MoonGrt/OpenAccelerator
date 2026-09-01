// Append-only key/value tensor storage for a statically bounded token window.
// A token becomes visible only after all ELEMENTS_PER_TOKEN K/V pairs arrive.
module KvTensorBuffer #(
  parameter integer DATA_WIDTH = 8,
  parameter integer MAX_TOKENS = 4,
  parameter integer ELEMENTS_PER_TOKEN = 3,
  parameter integer TOKEN_WIDTH = MAX_TOKENS <= 1 ? 1 : $clog2(MAX_TOKENS),
  parameter integer ELEMENT_WIDTH = ELEMENTS_PER_TOKEN <= 1 ? 1 : $clog2(ELEMENTS_PER_TOKEN),
  parameter integer LENGTH_WIDTH = $clog2(MAX_TOKENS + 1)
) (
  input  wire                            clk,
  input  wire                            reset,
  input  wire                            clear,
  input  wire                            append_valid,
  output wire                            append_ready,
  input  wire signed [DATA_WIDTH-1:0]    append_key,
  input  wire signed [DATA_WIDTH-1:0]    append_value,
  output wire        [LENGTH_WIDTH-1:0]  visible_tokens,
  output wire                            full,
  input  wire                            read_valid,
  output wire                            read_ready,
  input  wire                            read_is_value,
  input  wire        [TOKEN_WIDTH-1:0]   read_token,
  input  wire        [ELEMENT_WIDTH-1:0] read_element,
  output wire                            read_error,
  output wire                            response_valid,
  input  wire                            response_ready,
  output wire signed [DATA_WIDTH-1:0]    response_data
);
  localparam integer TOTAL_ELEMENTS = MAX_TOKENS * ELEMENTS_PER_TOKEN;
  localparam integer ADDRESS_WIDTH = TOTAL_ELEMENTS <= 1 ? 1 : $clog2(TOTAL_ELEMENTS);
  localparam [LENGTH_WIDTH-1:0] MAX_TOKEN_COUNT = LENGTH_WIDTH'(MAX_TOKENS);
  localparam [ELEMENT_WIDTH-1:0] ELEMENT_LIMIT = ELEMENT_WIDTH'(ELEMENTS_PER_TOKEN);
  localparam [ELEMENT_WIDTH-1:0] LAST_ELEMENT = ELEMENT_WIDTH'(ELEMENTS_PER_TOKEN - 1);

  reg signed [DATA_WIDTH-1:0] key_memory [0:TOTAL_ELEMENTS-1];
  reg signed [DATA_WIDTH-1:0] value_memory [0:TOTAL_ELEMENTS-1];
  reg [LENGTH_WIDTH-1:0] length;
  reg [ELEMENT_WIDTH-1:0] append_element;
  reg response_pending;
  reg signed [DATA_WIDTH-1:0] response_register;
  wire [ADDRESS_WIDTH-1:0] append_token_base;
  wire [ADDRESS_WIDTH-1:0] read_token_base;
  wire [ADDRESS_WIDTH-1:0] append_address;
  wire [ADDRESS_WIDTH-1:0] read_address;
  wire read_in_range;

  initial begin
    if (DATA_WIDTH < 1 || MAX_TOKENS < 1 || ELEMENTS_PER_TOKEN < 1)
      $error("KvTensorBuffer parameters must be positive");
  end

  assign visible_tokens = length;
  assign full = length == MAX_TOKEN_COUNT;
  assign append_ready = !clear && !full;
  assign append_token_base = ADDRESS_WIDTH'(length * ELEMENTS_PER_TOKEN);
  assign read_token_base = ADDRESS_WIDTH'(read_token * ELEMENTS_PER_TOKEN);
  assign append_address = append_token_base + ADDRESS_WIDTH'(append_element);
  assign read_address = read_token_base + ADDRESS_WIDTH'(read_element);
  assign read_in_range = (LENGTH_WIDTH'(read_token) < length) &&
                         (read_element < ELEMENT_LIMIT);
  assign read_error = read_valid && !read_in_range;
  assign read_ready = !clear && (!response_pending || response_ready) && read_in_range;
  assign response_valid = response_pending;
  assign response_data = response_register;

  always @(posedge clk) begin
    if (reset || clear) begin
      length <= '0;
      append_element <= '0;
      response_pending <= 1'b0;
      response_register <= '0;
    end else begin
      if (append_valid && append_ready) begin
        key_memory[append_address] <= append_key;
        value_memory[append_address] <= append_value;
        if (append_element == LAST_ELEMENT) begin
          append_element <= '0;
          length <= length + 1'b1;
        end else begin
          append_element <= append_element + 1'b1;
        end
      end

      if (response_valid && response_ready)
        response_pending <= 1'b0;
      if (read_valid && read_ready) begin
        response_register <= read_is_value ? value_memory[read_address] : key_memory[read_address];
        response_pending <= 1'b1;
      end
    end
  end
endmodule
