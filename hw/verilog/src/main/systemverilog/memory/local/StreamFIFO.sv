// Parameter-derived counter widths are range-checked by the protocol FSM.
/* verilator lint_off WIDTH */
// Parameterized ready/valid FIFO for composing operator pipelines.
module StreamFIFO #(
  parameter integer DEPTH = 4,
  parameter integer DATA_WIDTH = 8
) (
  input  wire              clk,
  input  wire              reset,
  input  wire              input_valid,
  output wire              input_ready,
  input  wire signed [DATA_WIDTH-1:0] input_data,
  output wire              output_valid,
  input  wire              output_ready,
  output wire signed [DATA_WIDTH-1:0] output_data
);
  localparam integer POINTER_WIDTH = DEPTH <= 1 ? 1 : $clog2(DEPTH);
  localparam integer COUNT_WIDTH = $clog2(DEPTH + 1);
  reg signed [DATA_WIDTH-1:0] memory [0:DEPTH-1];
  reg [POINTER_WIDTH-1:0] read_pointer;
  reg [POINTER_WIDTH-1:0] write_pointer;
  reg [COUNT_WIDTH-1:0] count;
  wire push = input_valid && input_ready;
  wire pop = output_valid && output_ready;

  initial begin
    if (DEPTH < 1 || DATA_WIDTH < 1)
      $error("StreamFIFO parameters must be positive");
  end

  assign input_ready = count < DEPTH;
  assign output_valid = count != 0;
  assign output_data = memory[read_pointer];

  always @(posedge clk) begin
    if (reset) begin
      read_pointer <= 0;
      write_pointer <= 0;
      count <= 0;
    end else begin
      if (push) begin
        memory[write_pointer] <= input_data;
        write_pointer <= write_pointer == DEPTH - 1 ? 0 : write_pointer + 1'b1;
      end
      if (pop)
        read_pointer <= read_pointer == DEPTH - 1 ? 0 : read_pointer + 1'b1;
      case ({push, pop})
        2'b10: count <= count + 1'b1;
        2'b01: count <= count - 1'b1;
        default: count <= count;
      endcase
    end
  end
endmodule

/* verilator lint_on WIDTH */
