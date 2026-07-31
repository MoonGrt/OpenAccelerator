module LeNet5StreamMap (
  input  wire                    second_layer,
  input  wire [3:0]              output_channel,
  input  wire [7:0]              tap,
  output wire [10:0]             address
);
  assign address = second_layer
    ? 150 + (tap / 25) * 300 + output_channel * 25 + tap % 25
    : output_channel * 25 + tap;
endmodule
