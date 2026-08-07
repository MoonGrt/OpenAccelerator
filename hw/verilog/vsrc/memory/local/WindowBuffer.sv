module LeNet5WindowBuffer (
  input  wire                    second_layer,
  input  wire [4:0]              row,
  input  wire [4:0]              col,
  input  wire [7:0]              tap,
  output wire [12:0]             address
);
  wire [12:0] row_ext = {8'd0, row};
  wire [12:0] col_ext = {8'd0, col};
  wire [12:0] tap_ext = {5'd0, tap};
  wire [12:0] kernel_tap = tap_ext % 13'd25;

  assign address = second_layer
    ? (tap_ext / 13'd25) * 13'd144 +
      (row_ext + kernel_tap / 13'd5) * 13'd12 +
      col_ext + kernel_tap % 13'd5
    : (row_ext + tap_ext / 13'd5) * 13'd28 +
      col_ext + tap_ext % 13'd5;
endmodule
