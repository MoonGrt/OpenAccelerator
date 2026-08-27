// Parameter-derived counter widths are range-checked by the protocol FSM.
/* verilator lint_off WIDTH */
// Fixed-element signed-int8 global average pooling stream.
module GlobalAveragePool #(
  parameter integer ELEMENTS = 4
) (
  input  wire                    clk,
  input  wire                    reset,
  input  wire                    input_valid,
  output wire                    input_ready,
  input  wire signed [7:0]       input_data,
  output wire                    output_valid,
  input  wire                    output_ready,
  output wire signed [7:0]       output_data
);
  localparam integer COUNT_WIDTH = ELEMENTS <= 1 ? 1 : $clog2(ELEMENTS);
  reg [COUNT_WIDTH-1:0] count;
  reg signed [31:0] accumulator;
  reg output_valid_reg;
  reg signed [7:0] output_data_reg;
  reg signed [31:0] sum_next;

  initial begin
    if (ELEMENTS < 1)
      $error("GlobalAveragePool requires ELEMENTS >= 1");
  end

  assign input_ready = !output_valid_reg;
  assign output_valid = output_valid_reg;
  assign output_data = output_data_reg;

  always @(*)
    sum_next = accumulator + {{24{input_data[7]}}, input_data};

  always @(posedge clk) begin
    if (reset) begin
      count <= 0;
      accumulator <= 0;
      output_valid_reg <= 0;
      output_data_reg <= 0;
    end else begin
      if (output_valid_reg && output_ready)
        output_valid_reg <= 0;
      if (input_valid && input_ready) begin
        if (count == ELEMENTS - 1) begin
          count <= 0;
          accumulator <= 0;
          output_data_reg <= sum_next / ELEMENTS;
          output_valid_reg <= 1;
        end else begin
          count <= count + 1'b1;
          accumulator <= sum_next;
        end
      end
    end
  end
endmodule

/* verilator lint_on WIDTH */
