module SkidBuffer #(parameter integer DATA_WIDTH=8) (
  input wire clk, input wire reset,
  input wire input_valid, output wire input_ready,
  input wire [DATA_WIDTH-1:0] input_data,
  output wire output_valid, input wire output_ready,
  output wire [DATA_WIDTH-1:0] output_data
);
  reg full; reg [DATA_WIDTH-1:0] data;
  assign input_ready = !full || output_ready;
  assign output_valid = full;
  assign output_data = data;
  always @(posedge clk) begin
    if (reset) full<=0;
    else if (input_ready) begin full<=input_valid; if (input_valid) data<=input_data; end
  end
endmodule
