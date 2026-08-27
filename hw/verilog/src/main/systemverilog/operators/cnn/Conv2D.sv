// Standard convolution dot product for one output pixel/channel.
module Conv2D #(
  parameter integer IN_CHANNELS = 1,
  parameter integer KERNEL_SIZE = 3,
  parameter integer TAPS = IN_CHANNELS * KERNEL_SIZE * KERNEL_SIZE
) (
  input  wire [TAPS*8-1:0]      input_data,
  input  wire [TAPS*8-1:0]      weight_data,
  input  wire signed [31:0]     bias,
  output wire signed [31:0]     result
);
  ConvDot #(.TAPS(TAPS)) dot (
    .input_data(input_data), .weight_data(weight_data),
    .bias(bias), .result(result)
  );
endmodule

// Shared implementation local to the SystemVerilog backend.
// Kept next to its sole wrapper so the tap contract cannot drift.
/* verilator lint_off DECLFILENAME */
module ConvDot #(
  parameter integer TAPS = 9
) (
  input  wire [TAPS*8-1:0]  input_data,
  input  wire [TAPS*8-1:0]  weight_data,
  input  wire signed [31:0] bias,
  output reg  signed [31:0] result
);
  reg signed [31:0] accumulator;
  reg signed [15:0] product;
  integer tap;

  always @(*) begin
    accumulator = bias;
    product = 0;
    for (tap = 0; tap < TAPS; tap = tap + 1) begin
      product = $signed(input_data[tap*8 +: 8]) *
                $signed(weight_data[tap*8 +: 8]);
      accumulator = accumulator + {{16{product[15]}}, product};
    end
    result = accumulator;
  end
endmodule
/* verilator lint_on DECLFILENAME */
