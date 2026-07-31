module LeNet5WindowBuffer (
  input  wire                    second_layer,
  input  wire [4:0]              row,
  input  wire [4:0]              col,
  input  wire [7:0]              tap,
  output wire [12:0]             address
);
  assign address = second_layer
    ? (tap / 25) * 144 + (row + (tap % 25) / 5) * 12 +
      col + (tap % 25) % 5
    : (row + tap / 5) * 28 + col + tap % 5;
endmodule
