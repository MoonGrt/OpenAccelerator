// Row-major static-axis tensor split with independent ready/valid outputs.
module Split #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ELEMENTS = 6,
  parameter integer AXIS_DIMENSION = 3,
  parameter integer INNER_SIZE = 1,
  parameter integer OUTPUTS = 2,
  parameter integer SPLIT0 = 1,
  parameter integer SPLIT1 = 2,
  parameter integer SPLIT2 = 0,
  parameter integer SPLIT3 = 0
) (
  input  wire                          clk,
  input  wire                          reset,
  input  wire                          input_valid,
  output wire                          input_ready,
  input  wire [DATA_WIDTH-1:0]         input_data,
  output reg  [OUTPUTS-1:0]            output_valid,
  input  wire [OUTPUTS-1:0]            output_ready,
  output wire [OUTPUTS*DATA_WIDTH-1:0] output_data
);
  localparam integer SELECT_WIDTH = OUTPUTS <= 1 ? 1 : $clog2(OUTPUTS);
  integer input_index;
  integer axis_coordinate;
  reg [SELECT_WIDTH-1:0] selected_output;
  integer split_sizes [0:3];
  integer boundary;
  integer port;

  assign input_ready = output_ready[selected_output];
  generate
    for (genvar output_port = 0; output_port < OUTPUTS; output_port = output_port + 1) begin : gen_output_data
      assign output_data[output_port*DATA_WIDTH +: DATA_WIDTH] = input_data;
    end
  endgenerate

  always @(*) begin
    split_sizes[0] = SPLIT0; split_sizes[1] = SPLIT1;
    split_sizes[2] = SPLIT2; split_sizes[3] = SPLIT3;
    axis_coordinate = (input_index / INNER_SIZE) % AXIS_DIMENSION;
    selected_output = 0;
    boundary = split_sizes[0];
    for (port = 1; port < OUTPUTS; port = port + 1) begin
      if (axis_coordinate >= boundary)
        selected_output = port[SELECT_WIDTH-1:0];
      boundary = boundary + split_sizes[port];
    end
    output_valid = {OUTPUTS{1'b0}};
    output_valid[selected_output] = input_valid;
  end

  always @(posedge clk) begin
    if (reset)
      input_index <= 0;
    else if (input_valid && input_ready)
      input_index <= input_index == ELEMENTS - 1 ? 0 : input_index + 1;
  end
endmodule
