module StreamFork #(parameter integer DATA_WIDTH=8, parameter integer OUTPUTS=2) (
  input wire clk, input wire reset,
  input wire input_valid, output wire input_ready,
  input wire [DATA_WIDTH-1:0] input_data,
  output wire [OUTPUTS-1:0] output_valid,
  input wire [OUTPUTS-1:0] output_ready,
  output wire [OUTPUTS*DATA_WIDTH-1:0] output_data
);
  reg [OUTPUTS-1:0] pending;
  reg [DATA_WIDTH-1:0] data;
  integer port;
  assign input_ready = pending == 0;
  assign output_valid = pending;
  generate
    for (genvar p = 0; p < OUTPUTS; p = p + 1) begin : gen_output_data
      assign output_data[p*DATA_WIDTH +: DATA_WIDTH] = data;
    end
  endgenerate
  always @(posedge clk) begin
    if (reset) pending<=0;
    else begin
      for (port=0;port<OUTPUTS;port=port+1) if (pending[port] && output_ready[port]) pending[port]<=0;
      if (input_valid && input_ready) begin data<=input_data; pending<={OUTPUTS{1'b1}}; end
    end
  end
endmodule
