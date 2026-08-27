// Parameterized normalization intentionally widens intermediate expressions.
/* verilator lint_off WIDTH */
// Blocking assignments below are local square-root temporaries, not state.
/* verilator lint_off BLKSEQ */
module AffineLayerNorm #(
  parameter integer ELEMENTS = 4,
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32,
  parameter integer OUTPUT_SCALE = 16
) (
  input wire clk, input wire reset,
  input wire input_valid, output wire input_ready,
  input wire signed [DATA_WIDTH-1:0] input_data,
  input wire signed [DATA_WIDTH-1:0] gamma,
  input wire signed [DATA_WIDTH-1:0] beta,
  output wire output_valid, input wire output_ready,
  output reg signed [DATA_WIDTH-1:0] output_data
);
  localparam LOAD=0, VARIANCE=1, OUTPUT=2;
  integer state, index, bit_number;
  reg signed [DATA_WIDTH-1:0] values [0:ELEMENTS-1];
  reg signed [ACC_WIDTH-1:0] sum, mean;
  reg [2*ACC_WIDTH-1:0] variance_sum;
  reg [ACC_WIDTH-1:0] denominator, root, trial;
  reg signed [2*ACC_WIDTH-1:0] difference, normalized, affine;
  assign input_ready = state == LOAD;
  assign output_valid = state == OUTPUT;
  always @(*) begin
    difference = values[index] - mean;
    normalized = difference * OUTPUT_SCALE / $signed({1'b0, denominator});
    affine = normalized * gamma;
    affine = (affine < 0 ? -((-affine + 32) / 64) : (affine + 32) / 64) + beta;
    output_data = affine > ((1 << (DATA_WIDTH-1))-1) ? ((1 << (DATA_WIDTH-1))-1) :
                  affine < -(1 << (DATA_WIDTH-1)) ? -(1 << (DATA_WIDTH-1)) : affine;
  end
  always @(posedge clk) begin
    if (reset) begin state<=LOAD; index<=0; sum<=0; mean<=0; variance_sum<=0; denominator<=1; end
    else case (state)
      LOAD: if (input_valid) begin
        values[index] <= input_data;
        if (index == ELEMENTS-1) begin mean <= (sum + input_data) / ELEMENTS; index<=0; sum<=0; variance_sum<=0; state<=VARIANCE; end
        else begin sum <= sum + input_data; index <= index + 1; end
      end
      VARIANCE: begin
        variance_sum <= variance_sum + difference*difference;
        if (index == ELEMENTS-1) begin
          root = 0;
          for (bit_number=ACC_WIDTH-1; bit_number>=0; bit_number=bit_number-1) begin
            trial = root | (1 << bit_number);
            if (trial*trial <= (variance_sum + difference*difference)/ELEMENTS) root = trial;
          end
          denominator <= root == 0 ? 1 : root; index<=0; state<=OUTPUT;
        end else index <= index + 1;
      end
      OUTPUT: if (output_ready) begin
        if (index == ELEMENTS-1) begin index<=0; state<=LOAD; end else index<=index+1;
      end
    endcase
  end
endmodule
/* verilator lint_on BLKSEQ */
/* verilator lint_on WIDTH */
