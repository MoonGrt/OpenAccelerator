module LeNet5StreamMap (
  input  wire                    second_layer,
  input  wire [3:0]              output_channel,
  input  wire [7:0]              tap,
  output wire [11:0]             address
);
  // Kernels use OIHW ordering. Conv1 occupies [0, 149], followed by
  // Conv2's 16 output channels, each containing 6*5*5 taps.
  wire [11:0] output_channel_ext = {8'd0, output_channel};
  wire [11:0] tap_ext = {4'd0, tap};
  assign address = second_layer
    ? 12'd150 + output_channel_ext * 12'd150 + tap_ext
    : output_channel_ext * 12'd25 + tap_ext;
endmodule
