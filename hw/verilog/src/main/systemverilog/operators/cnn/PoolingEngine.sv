// Iterative random-access max/average pooling core for arbitrary static windows.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
module PoolingEngine #(
  parameter integer CHANNELS=1, INPUT_HEIGHT=4, INPUT_WIDTH=4,
  parameter integer KERNEL_HEIGHT=2, KERNEL_WIDTH=2,
  parameter integer STRIDE_HEIGHT=2, STRIDE_WIDTH=2,
  parameter integer PAD_HEIGHT=0, PAD_WIDTH=0,
  parameter integer AVERAGE=0, DATA_WIDTH=8, ACC_WIDTH=32
) (
  input wire clk, input wire reset, input wire start,
  output reg busy, output reg done,
  output reg [31:0] input_address,
  input wire signed [DATA_WIDTH-1:0] input_data,
  output reg write_valid, output reg [31:0] write_address,
  output reg signed [DATA_WIDTH-1:0] write_data
);
  localparam integer OUTPUT_HEIGHT=(INPUT_HEIGHT+2*PAD_HEIGHT-KERNEL_HEIGHT)/STRIDE_HEIGHT+1;
  localparam integer OUTPUT_WIDTH=(INPUT_WIDTH+2*PAD_WIDTH-KERNEL_WIDTH)/STRIDE_WIDTH+1;
  localparam integer OUTPUT_ELEMENTS=CHANNELS*OUTPUT_HEIGHT*OUTPUT_WIDTH;
  localparam integer TAPS=KERNEL_HEIGHT*KERNEL_WIDTH;
  localparam signed [DATA_WIDTH-1:0] MINIMUM=-(1 << (DATA_WIDTH-1));
  integer output_index, tap_index, channel, output_row, output_column;
  integer kernel_row, kernel_column, source_row, source_column;
  reg source_valid;
  reg signed [ACC_WIDTH-1:0] accumulator, sample, next_accumulator, magnitude, rounded;
  always @(*) begin
    channel=output_index/(OUTPUT_HEIGHT*OUTPUT_WIDTH);
    output_row=(output_index/OUTPUT_WIDTH)%OUTPUT_HEIGHT;
    output_column=output_index%OUTPUT_WIDTH;
    kernel_row=tap_index/KERNEL_WIDTH; kernel_column=tap_index%KERNEL_WIDTH;
    source_row=output_row*STRIDE_HEIGHT+kernel_row-PAD_HEIGHT;
    source_column=output_column*STRIDE_WIDTH+kernel_column-PAD_WIDTH;
    source_valid=source_row>=0 && source_row<INPUT_HEIGHT && source_column>=0 && source_column<INPUT_WIDTH;
    input_address=source_valid
        ? channel*INPUT_HEIGHT*INPUT_WIDTH+source_row*INPUT_WIDTH+source_column
        : 0;
    sample=source_valid ? input_data : (AVERAGE ? 0 : MINIMUM);
    next_accumulator=tap_index==0 ? sample :
                     (AVERAGE ? accumulator+sample : (accumulator>sample ? accumulator : sample));
    magnitude=next_accumulator<0 ? -next_accumulator : next_accumulator;
    rounded=(magnitude+TAPS/2)/TAPS;
    if (AVERAGE) write_data=next_accumulator<0 ? -rounded : rounded;
    else write_data=next_accumulator;
    write_address=output_index;
  end
  always @(posedge clk) begin
    if (reset) begin busy<=0; done<=0; write_valid<=0; output_index<=0; tap_index<=0; accumulator<=0; end
    else begin
      done<=0; write_valid<=0;
      if (!busy && start) begin busy<=1; output_index<=0; tap_index<=0; accumulator<=0; end
      else if (busy) begin
        accumulator<=next_accumulator;
        if (tap_index==TAPS-1) begin
          write_valid<=1; tap_index<=0; accumulator<=0;
          if (output_index==OUTPUT_ELEMENTS-1) begin output_index<=0; busy<=0; done<=1; end
          else output_index<=output_index+1;
        end else tap_index<=tap_index+1;
      end
    end
  end
endmodule
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
