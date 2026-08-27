// Parameter-derived counter widths are range-checked by the protocol FSM.
/* verilator lint_off WIDTH */
// Concatenate fixed-length A and B streams without storing their payloads.
module Concat #(
  parameter integer A_ELEMENTS = 2,
  parameter integer B_ELEMENTS = 3
) (
  input  wire              clk,
  input  wire              reset,
  input  wire              a_valid,
  output wire              a_ready,
  input  wire signed [7:0] a_data,
  input  wire              b_valid,
  output wire              b_ready,
  input  wire signed [7:0] b_data,
  output wire              output_valid,
  input  wire              output_ready,
  output wire signed [7:0] output_data
);
  localparam integer MAX_ELEMENTS = A_ELEMENTS > B_ELEMENTS ? A_ELEMENTS : B_ELEMENTS;
  localparam integer COUNT_WIDTH = MAX_ELEMENTS <= 1 ? 1 : $clog2(MAX_ELEMENTS);
  reg select_b;
  reg [COUNT_WIDTH-1:0] count;

  initial begin
    if (A_ELEMENTS < 1 || B_ELEMENTS < 1)
      $error("Concat requires non-empty inputs");
  end

  assign a_ready = !select_b && output_ready;
  assign b_ready = select_b && output_ready;
  assign output_valid = select_b ? b_valid : a_valid;
  assign output_data = select_b ? b_data : a_data;

  always @(posedge clk) begin
    if (reset) begin
      select_b <= 0;
      count <= 0;
    end else if (output_valid && output_ready) begin
      if (!select_b) begin
        if (count == A_ELEMENTS - 1) begin
          select_b <= 1;
          count <= 0;
        end else begin
          count <= count + 1'b1;
        end
      end else begin
        if (count == B_ELEMENTS - 1) begin
          select_b <= 0;
          count <= 0;
        end else begin
          count <= count + 1'b1;
        end
      end
    end
  end
endmodule

/* verilator lint_on WIDTH */
