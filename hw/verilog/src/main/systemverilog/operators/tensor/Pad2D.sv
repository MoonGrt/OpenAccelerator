// Buffered CHW stream wrapper for static two-dimensional padding.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
module Pad2D #(
  parameter integer CHANNELS=1, INPUT_HEIGHT=2, INPUT_WIDTH=2,
  parameter integer PAD_TOP=0, PAD_BOTTOM=0, PAD_LEFT=0, PAD_RIGHT=0,
  parameter integer DATA_WIDTH=8, parameter integer PAD_VALUE=0
) (
  input wire clk, input wire reset,
  input wire input_valid, output wire input_ready,
  input wire signed [DATA_WIDTH-1:0] input_data,
  output wire output_valid, input wire output_ready,
  output reg signed [DATA_WIDTH-1:0] output_data
);
  localparam integer INPUT_ELEMENTS=CHANNELS*INPUT_HEIGHT*INPUT_WIDTH;
  localparam integer OUTPUT_HEIGHT=INPUT_HEIGHT+PAD_TOP+PAD_BOTTOM;
  localparam integer OUTPUT_WIDTH=INPUT_WIDTH+PAD_LEFT+PAD_RIGHT;
  localparam integer OUTPUT_ELEMENTS=CHANNELS*OUTPUT_HEIGHT*OUTPUT_WIDTH;
  reg signed [DATA_WIDTH-1:0] memory [0:INPUT_ELEMENTS-1];
  integer input_index, output_index, channel, row, column, source;
  reg loaded;
  assign input_ready = !loaded;
  assign output_valid = loaded;
  always @(*) begin
    channel = output_index / (OUTPUT_HEIGHT*OUTPUT_WIDTH);
    row = (output_index / OUTPUT_WIDTH) % OUTPUT_HEIGHT;
    column = output_index % OUTPUT_WIDTH;
    source = channel*INPUT_HEIGHT*INPUT_WIDTH +
             (row-PAD_TOP)*INPUT_WIDTH + column-PAD_LEFT;
    if (row < PAD_TOP || row >= PAD_TOP+INPUT_HEIGHT ||
        column < PAD_LEFT || column >= PAD_LEFT+INPUT_WIDTH)
      output_data = PAD_VALUE;
    else output_data = memory[source];
  end
  always @(posedge clk) begin
    if (reset) begin input_index<=0; output_index<=0; loaded<=0; end
    else begin
      if (input_valid && input_ready) begin
        memory[input_index] <= input_data;
        if (input_index == INPUT_ELEMENTS-1) begin input_index<=0; loaded<=1; end
        else input_index <= input_index+1;
      end
      if (output_valid && output_ready) begin
        if (output_index == OUTPUT_ELEMENTS-1) begin output_index<=0; loaded<=0; end
        else output_index <= output_index+1;
      end
    end
  end
endmodule
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
