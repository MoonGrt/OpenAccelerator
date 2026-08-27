module TensorBuffer #(
  parameter integer DATA_WIDTH=8,
  parameter integer ELEMENTS=16,
  parameter integer READ_PORTS=1,
  parameter integer ADDRESS_WIDTH=$clog2(ELEMENTS)
) (
  input wire clk, input wire reset, input wire clear,
  input wire write_valid, input wire [ADDRESS_WIDTH-1:0] write_address,
  input wire signed [DATA_WIDTH-1:0] write_data,
  input wire [READ_PORTS*ADDRESS_WIDTH-1:0] read_address,
  output reg signed [READ_PORTS*DATA_WIDTH-1:0] read_data,
  output reg transaction_valid
);
  reg signed [DATA_WIDTH-1:0] memory [0:ELEMENTS-1];
  integer writes, port;
  always @(*) for (port=0; port<READ_PORTS; port=port+1)
    read_data[port*DATA_WIDTH +: DATA_WIDTH] = memory[read_address[port*ADDRESS_WIDTH +: ADDRESS_WIDTH]];
  always @(posedge clk) begin
    if (reset || clear) begin writes<=0; transaction_valid<=0; end
    else if (write_valid && !transaction_valid) begin
      memory[write_address] <= write_data;
      if (writes == ELEMENTS-1) transaction_valid<=1; else writes<=writes+1;
    end
  end
endmodule
