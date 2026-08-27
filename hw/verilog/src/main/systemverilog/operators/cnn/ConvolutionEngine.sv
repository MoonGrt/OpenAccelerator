// Iterative random-access convolution core used by generated network mappings.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
module ConvolutionEngine #(
  parameter integer INPUT_CHANNELS=1, OUTPUT_CHANNELS=1,
  parameter integer INPUT_HEIGHT=4, INPUT_WIDTH=4,
  parameter integer KERNEL_HEIGHT=3, KERNEL_WIDTH=3,
  parameter integer STRIDE_HEIGHT=1, STRIDE_WIDTH=1,
  parameter integer PAD_HEIGHT=0, PAD_WIDTH=0,
  parameter integer DILATION_HEIGHT=1, DILATION_WIDTH=1,
  parameter integer GROUPS=1, DATA_WIDTH=8, ACC_WIDTH=32
) (
  input wire clk, input wire reset, input wire start,
  output reg busy, output reg done,
  output reg [31:0] input_address,
  input wire signed [DATA_WIDTH-1:0] input_data,
  output reg [31:0] weight_address,
  input wire signed [DATA_WIDTH-1:0] weight_data,
  output reg [31:0] bias_address,
  input wire signed [ACC_WIDTH-1:0] bias_data,
  output reg write_valid, output reg [31:0] write_address,
  output reg signed [ACC_WIDTH-1:0] write_data
);
  localparam integer EFFECTIVE_H=DILATION_HEIGHT*(KERNEL_HEIGHT-1)+1;
  localparam integer EFFECTIVE_W=DILATION_WIDTH*(KERNEL_WIDTH-1)+1;
  localparam integer OUTPUT_HEIGHT=(INPUT_HEIGHT+2*PAD_HEIGHT-EFFECTIVE_H)/STRIDE_HEIGHT+1;
  localparam integer OUTPUT_WIDTH=(INPUT_WIDTH+2*PAD_WIDTH-EFFECTIVE_W)/STRIDE_WIDTH+1;
  localparam integer OUTPUT_ELEMENTS=OUTPUT_CHANNELS*OUTPUT_HEIGHT*OUTPUT_WIDTH;
  localparam integer GROUP_INPUTS=INPUT_CHANNELS/GROUPS;
  localparam integer GROUP_OUTPUTS=OUTPUT_CHANNELS/GROUPS;
  localparam integer TAPS=GROUP_INPUTS*KERNEL_HEIGHT*KERNEL_WIDTH;
  integer output_index, tap_index, output_channel, output_row, output_column;
  integer local_channel, input_channel, kernel_row, kernel_column, source_row, source_column;
  reg source_valid;
  reg signed [ACC_WIDTH-1:0] accumulator, product, next_accumulator;
  always @(*) begin
    output_channel=output_index/(OUTPUT_HEIGHT*OUTPUT_WIDTH);
    output_row=(output_index/OUTPUT_WIDTH)%OUTPUT_HEIGHT;
    output_column=output_index%OUTPUT_WIDTH;
    local_channel=tap_index/(KERNEL_HEIGHT*KERNEL_WIDTH);
    kernel_row=(tap_index/KERNEL_WIDTH)%KERNEL_HEIGHT;
    kernel_column=tap_index%KERNEL_WIDTH;
    input_channel=(output_channel/GROUP_OUTPUTS)*GROUP_INPUTS+local_channel;
    source_row=output_row*STRIDE_HEIGHT+kernel_row*DILATION_HEIGHT-PAD_HEIGHT;
    source_column=output_column*STRIDE_WIDTH+kernel_column*DILATION_WIDTH-PAD_WIDTH;
    source_valid=source_row>=0 && source_row<INPUT_HEIGHT && source_column>=0 && source_column<INPUT_WIDTH;
    input_address=source_valid
        ? input_channel*INPUT_HEIGHT*INPUT_WIDTH+source_row*INPUT_WIDTH+source_column
        : 0;
    weight_address=output_channel*TAPS+tap_index;
    bias_address=output_channel;
    product=source_valid ? input_data*weight_data : 0;
    next_accumulator=(tap_index==0 ? bias_data : accumulator)+product;
    write_address=output_index;
    write_data=next_accumulator;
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
