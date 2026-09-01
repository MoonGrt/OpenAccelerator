// Complete-tensor storage retained until every consumer releases its reference.
module ReferenceCountBuffer #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ELEMENTS = 4,
  parameter integer CONSUMERS = 3,
  parameter integer ADDRESS_WIDTH = ELEMENTS <= 1 ? 1 : $clog2(ELEMENTS)
) (
  input  wire                                  clk,
  input  wire                                  reset,
  input  wire                                  write_valid,
  output wire                                  write_ready,
  input  wire [ADDRESS_WIDTH-1:0]              write_address,
  input  wire signed [DATA_WIDTH-1:0]          write_data,
  input  wire [CONSUMERS*ADDRESS_WIDTH-1:0]    read_address,
  output reg  signed [CONSUMERS*DATA_WIDTH-1:0] read_data,
  output wire [CONSUMERS-1:0]                  consumer_valid,
  input  wire [CONSUMERS-1:0]                  consumer_release
);
  localparam integer COUNT_WIDTH = ELEMENTS <= 1 ? 1 : $clog2(ELEMENTS + 1);
  localparam [COUNT_WIDTH-1:0] LAST_WRITE = COUNT_WIDTH'(ELEMENTS - 1);
  reg signed [DATA_WIDTH-1:0] memory [0:ELEMENTS-1];
  reg [COUNT_WIDTH-1:0] write_count;
  reg [CONSUMERS-1:0] pending;
  integer consumer;

  initial begin
    if (DATA_WIDTH < 1 || ELEMENTS < 1 || CONSUMERS < 1)
      $error("ReferenceCountBuffer parameters must be positive");
  end

  assign write_ready = pending == 0;
  assign consumer_valid = pending;

  always @(*) begin
    read_data = 0;
    for (consumer = 0; consumer < CONSUMERS; consumer = consumer + 1)
      read_data[consumer*DATA_WIDTH +: DATA_WIDTH] =
          memory[read_address[consumer*ADDRESS_WIDTH +: ADDRESS_WIDTH]];
  end

  always @(posedge clk) begin
    if (reset) begin
      write_count <= 0;
      pending <= 0;
    end else if (pending != 0) begin
      pending <= pending & ~consumer_release;
    end else if (write_valid && write_ready) begin
      memory[write_address] <= write_data;
      if (write_count == LAST_WRITE) begin
        write_count <= 0;
        pending <= {CONSUMERS{1'b1}};
      end else begin
        write_count <= write_count + 1'b1;
      end
    end
  end
endmodule
