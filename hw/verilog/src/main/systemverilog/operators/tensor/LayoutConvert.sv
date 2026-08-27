// Parameter-derived counter widths are range-checked by the protocol FSM.
/* verilator lint_off WIDTH */
// Buffered CHW<->HWC layout conversion for a fixed tensor shape.
module LayoutConvert #(
  parameter integer CHANNELS = 2,
  parameter integer HEIGHT = 2,
  parameter integer WIDTH = 2,
  parameter integer CHW_TO_HWC = 1
) (
  input  wire              clk,
  input  wire              reset,
  input  wire              input_valid,
  output wire              input_ready,
  input  wire signed [7:0] input_data,
  output wire              output_valid,
  input  wire              output_ready,
  output wire signed [7:0] output_data
);
  localparam integer ELEMENTS = CHANNELS * HEIGHT * WIDTH;
  localparam integer INDEX_WIDTH = ELEMENTS <= 1 ? 1 : $clog2(ELEMENTS);
  localparam integer SPATIAL = HEIGHT * WIDTH;
  reg output_state;
  reg [INDEX_WIDTH-1:0] input_index;
  reg [INDEX_WIDTH-1:0] output_index;
  reg signed [7:0] memory [0:ELEMENTS-1];
  reg [INDEX_WIDTH-1:0] source_address;
  integer channel;
  integer spatial_index;

  initial begin
    if (CHANNELS < 1 || HEIGHT < 1 || WIDTH < 1)
      $error("LayoutConvert dimensions must be positive");
  end

  always @(*) begin
    if (CHW_TO_HWC) begin
      channel = output_index % CHANNELS;
      spatial_index = output_index / CHANNELS;
      source_address = channel * SPATIAL + spatial_index;
    end else begin
      channel = output_index / SPATIAL;
      spatial_index = output_index % SPATIAL;
      source_address = spatial_index * CHANNELS + channel;
    end
  end

  assign input_ready = !output_state;
  assign output_valid = output_state;
  assign output_data = memory[source_address];

  always @(posedge clk) begin
    if (reset) begin
      output_state <= 0;
      input_index <= 0;
      output_index <= 0;
    end else begin
      if (!output_state && input_valid && input_ready) begin
        memory[input_index] <= input_data;
        if (input_index == ELEMENTS - 1) begin
          input_index <= 0;
          output_index <= 0;
          output_state <= 1;
        end else begin
          input_index <= input_index + 1'b1;
        end
      end
      if (output_state && output_valid && output_ready) begin
        if (output_index == ELEMENTS - 1) begin
          output_index <= 0;
          output_state <= 0;
        end else begin
          output_index <= output_index + 1'b1;
        end
      end
    end
  end
endmodule

/* verilator lint_on WIDTH */
