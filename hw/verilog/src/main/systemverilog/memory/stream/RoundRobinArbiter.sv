// Fair ready/valid arbiter. Priority advances only after a completed transfer.
module RoundRobinArbiter #(
  parameter integer DATA_WIDTH = 8,
  parameter integer INPUTS = 3
) (
  input  wire                         clk,
  input  wire                         reset,
  input  wire [INPUTS-1:0]            input_valid,
  output reg  [INPUTS-1:0]            input_ready,
  input  wire [INPUTS*DATA_WIDTH-1:0] input_data,
  output reg                          output_valid,
  input  wire                         output_ready,
  output reg  [DATA_WIDTH-1:0]        output_data,
  output reg  [(INPUTS <= 2 ? 1 : $clog2(INPUTS))-1:0] output_index
);
  localparam integer INDEX_WIDTH = INPUTS <= 2 ? 1 : $clog2(INPUTS);
  localparam [INDEX_WIDTH-1:0] LAST_INDEX = INDEX_WIDTH'(INPUTS - 1);
  reg [INDEX_WIDTH-1:0] priority_index;
  integer offset;
  integer candidate;
  reg selected;

  initial begin
    if (DATA_WIDTH < 1 || INPUTS < 2)
      $error("RoundRobinArbiter requires positive width and at least two inputs");
  end

  always @(*) begin
    input_ready = 0;
    output_valid = 0;
    output_data = 0;
    output_index = 0;
    selected = 0;
    candidate = 0;
    for (offset = 0; offset < INPUTS; offset = offset + 1) begin
      candidate = int'(priority_index) + offset;
      if (candidate >= INPUTS)
        candidate = candidate - INPUTS;
      if (!selected && input_valid[candidate]) begin
        selected = 1;
        output_valid = 1;
        output_data = input_data[candidate*DATA_WIDTH +: DATA_WIDTH];
        output_index = candidate[INDEX_WIDTH-1:0];
        input_ready[candidate] = output_ready;
      end
    end
  end

  always @(posedge clk) begin
    if (reset)
      priority_index <= 0;
    else if (output_valid && output_ready)
      priority_index <= output_index == LAST_INDEX ? 0 : output_index + 1'b1;
  end
endmodule
