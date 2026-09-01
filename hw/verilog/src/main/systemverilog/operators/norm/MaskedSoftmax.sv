// Row-wise masked int8 softmax.
//
// A non-zero input_mask includes the corresponding sample. Masked samples do
// not contribute to the maximum or exponential sum and produce zero. If every
// sample is masked, the complete output row is zero.
/* verilator lint_off WIDTH */
module MaskedSoftmax #(
  parameter integer ELEMENTS = 4,
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32
) (
  input  wire                         clk,
  input  wire                         reset,
  input  wire                         input_valid,
  output wire                         input_ready,
  input  wire signed [DATA_WIDTH-1:0] input_data,
  input  wire                         input_mask,
  output wire                         output_valid,
  input  wire                         output_ready,
  output reg  signed [DATA_WIDTH-1:0] output_data
);
  localparam LOAD = 0, SUM = 1, OUTPUT = 2;
  localparam [4095:0] EXP_LUT = 4096'h00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000010001000100010001000100010001000100010001000100010001000100010001000100020002000200020002000200020002000300030003000300030004000400040004000500050005000600060006000700070008000800090009000a000a000b000c000c000d000e000f00100011001200130015001600170019001a001c001e00200022002400260029002b002e003100340038003b003f00430048004c00510056005c00620068006f0076007e0086008f009800a200ac00b700c300cf00dd00eb00fa010a011b012e01410156016c0183019c01b701d301f2021202340258027f02a802d403030334036903a203dd041d046104aa04f7054805a005fd065f06c9073907b0082f08b6094609df0a820b2f0be80cac0d7e0e5c0f4910461153127113a114e5163e17ad19341ad41c8f1e67205d227324ac2709298e2c3c2f163220355b38cc3c76405c448348ee4da252a457f85da563af6a1d70f5783e7fff;

  reg [1:0] state;
  reg signed [DATA_WIDTH-1:0] values [0:ELEMENTS-1];
  reg masks [0:ELEMENTS-1];
  reg signed [DATA_WIDTH-1:0] row_max;
  reg any_enabled;
  reg [ACC_WIDTH-1:0] exponent_sum;
  integer index;
  reg [7:0] difference;
  reg [15:0] exponent;
  reg [ACC_WIDTH-1:0] sum_next;
  reg [ACC_WIDTH-1:0] quotient;

  assign input_ready = state == LOAD;
  assign output_valid = state == OUTPUT;

  always @(*) begin
    difference = row_max - values[index];
    exponent = masks[index] ? EXP_LUT[difference*16 +: 16] : 16'd0;
    sum_next = exponent_sum + exponent;
    quotient = exponent_sum == 0 ? 0 : (exponent * 128 + exponent_sum / 2) / exponent_sum;
    output_data = (!masks[index] || !any_enabled) ? 0
                : quotient > 127 ? 127 : quotient[DATA_WIDTH-1:0];
  end

  always @(posedge clk) begin
    if (reset) begin
      state <= LOAD;
      index <= 0;
      row_max <= 0;
      any_enabled <= 0;
      exponent_sum <= 0;
    end else case (state)
      LOAD: if (input_valid) begin
        values[index] <= input_data;
        masks[index] <= input_mask;
        if (input_mask && (!any_enabled || input_data > row_max))
          row_max <= input_data;
        if (input_mask)
          any_enabled <= 1;
        if (index == ELEMENTS-1) begin
          index <= 0;
          exponent_sum <= 0;
          state <= SUM;
        end else begin
          index <= index + 1;
        end
      end
      SUM: begin
        exponent_sum <= sum_next;
        if (index == ELEMENTS-1) begin
          index <= 0;
          state <= OUTPUT;
        end else begin
          index <= index + 1;
        end
      end
      OUTPUT: if (output_ready) begin
        if (index == ELEMENTS-1) begin
          index <= 0;
          row_max <= 0;
          any_enabled <= 0;
          exponent_sum <= 0;
          state <= LOAD;
        end else begin
          index <= index + 1;
        end
      end
      default: state <= LOAD;
    endcase
  end
endmodule
/* verilator lint_on WIDTH */
