// Channel-parallel depthwise dot products with one elastic output stage.
module DepthwiseChannelEngine #(
  parameter integer CHANNEL_LANES = 2,
  parameter integer KERNEL_TAPS = 4,
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32
) (
  input  wire                                      clk,
  input  wire                                      reset,
  input  wire                                      input_valid,
  output wire                                      input_ready,
  input  wire [CHANNEL_LANES*KERNEL_TAPS*DATA_WIDTH-1:0] input_data,
  input  wire [CHANNEL_LANES*KERNEL_TAPS*DATA_WIDTH-1:0] weight_data,
  input  wire [CHANNEL_LANES*ACC_WIDTH-1:0]         bias_data,
  input  wire [CHANNEL_LANES-1:0]                   lane_mask,
  output reg                                       output_valid,
  input  wire                                      output_ready,
  output reg  [CHANNEL_LANES*ACC_WIDTH-1:0]         output_data
);
  integer lane;
  integer tap;
  reg signed [ACC_WIDTH-1:0] lane_sum [0:CHANNEL_LANES-1];
  reg signed [DATA_WIDTH-1:0] activation;
  reg signed [DATA_WIDTH-1:0] weight;

  assign input_ready = !output_valid || output_ready;

  always @(*) begin
    for (lane = 0; lane < CHANNEL_LANES; lane = lane + 1) begin
      lane_sum[lane] = $signed(bias_data[lane*ACC_WIDTH +: ACC_WIDTH]);
      for (tap = 0; tap < KERNEL_TAPS; tap = tap + 1) begin
        activation = $signed(input_data[(lane*KERNEL_TAPS+tap)*DATA_WIDTH +: DATA_WIDTH]);
        weight = $signed(weight_data[(lane*KERNEL_TAPS+tap)*DATA_WIDTH +: DATA_WIDTH]);
        if (lane_mask[lane])
          lane_sum[lane] = lane_sum[lane] + activation * weight;
      end
    end
  end

  always @(posedge clk) begin
    if (reset) begin
      output_valid <= 0;
      output_data <= 0;
    end else if (input_ready) begin
      output_valid <= input_valid;
      if (input_valid)
        for (lane = 0; lane < CHANNEL_LANES; lane = lane + 1)
          output_data[lane*ACC_WIDTH +: ACC_WIDTH] <=
              lane_mask[lane] ? lane_sum[lane] : {ACC_WIDTH{1'b0}};
    end
  end
endmodule
