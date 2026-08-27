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
  output wire signed [7:0] fifo_output_data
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
endmodule
