// Parameter-derived counter widths are range-checked by the protocol FSM.
/* verilator lint_off WIDTH */
// Buffered row-major image-to-window adapter with ready/valid backpressure.
module TensorWindowBuffer #(
  parameter integer IMAGE_WIDTH = 5,
  parameter integer IMAGE_HEIGHT = 4,
  parameter integer KERNEL_SIZE = 3,
  parameter integer STRIDE = 1
) (
  input  wire                                  clk,
  input  wire                                  reset,
  input  wire                                  input_valid,
  output wire                                  input_ready,
  input  wire signed [7:0]                     input_data,
  output wire                                  output_valid,
  input  wire                                  output_ready,
  output reg  [KERNEL_SIZE*KERNEL_SIZE*8-1:0] output_window
);
  localparam integer PIXELS = IMAGE_WIDTH * IMAGE_HEIGHT;
  localparam integer INPUT_COUNT_WIDTH = PIXELS <= 1 ? 1 : $clog2(PIXELS);
  localparam integer ROW_WIDTH = IMAGE_HEIGHT <= 1 ? 1 : $clog2(IMAGE_HEIGHT);
  localparam integer COL_WIDTH = IMAGE_WIDTH <= 1 ? 1 : $clog2(IMAGE_WIDTH);
  localparam integer LAST_ROW = IMAGE_HEIGHT - KERNEL_SIZE;
  localparam integer LAST_COL = IMAGE_WIDTH - KERNEL_SIZE;

  localparam STATE_LOAD = 1'b0;
  localparam STATE_OUTPUT = 1'b1;
  reg state;
  reg signed [7:0] pixel_memory [0:PIXELS-1];
  reg [INPUT_COUNT_WIDTH-1:0] input_count;
  reg [ROW_WIDTH-1:0] output_row;
  reg [COL_WIDTH-1:0] output_col;
  integer window_row;
  integer window_col;

  initial begin
    if (IMAGE_WIDTH < KERNEL_SIZE || IMAGE_HEIGHT < KERNEL_SIZE ||
        KERNEL_SIZE < 1 || STRIDE < 1)
      $error("TensorWindowBuffer parameters describe no valid window");
  end

  assign input_ready = state == STATE_LOAD;
  assign output_valid = state == STATE_OUTPUT;

  always @(*) begin
    output_window = {(KERNEL_SIZE*KERNEL_SIZE*8){1'b0}};
    for (window_row = 0; window_row < KERNEL_SIZE; window_row = window_row + 1)
      for (window_col = 0; window_col < KERNEL_SIZE; window_col = window_col + 1)
        output_window[(window_row*KERNEL_SIZE+window_col)*8 +: 8] =
          pixel_memory[(output_row+window_row)*IMAGE_WIDTH + output_col+window_col];
  end

  always @(posedge clk) begin
    if (reset) begin
      state <= STATE_LOAD;
      input_count <= 0;
      output_row <= 0;
      output_col <= 0;
    end else begin
      if (state == STATE_LOAD && input_valid && input_ready) begin
        pixel_memory[input_count] <= input_data;
        if (input_count == PIXELS - 1) begin
          input_count <= 0;
          output_row <= 0;
          output_col <= 0;
          state <= STATE_OUTPUT;
        end else begin
          input_count <= input_count + 1'b1;
        end
      end

      if (state == STATE_OUTPUT && output_valid && output_ready) begin
        if (output_col + STRIDE > LAST_COL) begin
          output_col <= 0;
          if (output_row + STRIDE > LAST_ROW) begin
            output_row <= 0;
            state <= STATE_LOAD;
          end else begin
            output_row <= output_row + STRIDE;
          end
        end else begin
          output_col <= output_col + STRIDE;
        end
      end
    end
  end
endmodule

/* verilator lint_on WIDTH */
