// Buffered rank-1..4 row-major static slice. Unused leading dimensions are one.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
module Slice #(
  parameter integer D0=1, D1=1, D2=1, D3=1,
  parameter integer START0=0, START1=0, START2=0, START3=0,
  parameter integer END0=D0, END1=D1, END2=D2, END3=D3,
  parameter integer STEP0=1, STEP1=1, STEP2=1, STEP3=1,
  parameter integer DATA_WIDTH=8
) (
  input wire clk, input wire reset,
  input wire input_valid, output wire input_ready,
  input wire signed [DATA_WIDTH-1:0] input_data,
  output wire output_valid, input wire output_ready,
  output reg signed [DATA_WIDTH-1:0] output_data
);
  localparam integer O0=(END0-START0+STEP0-1)/STEP0;
  localparam integer O1=(END1-START1+STEP1-1)/STEP1;
  localparam integer O2=(END2-START2+STEP2-1)/STEP2;
  localparam integer O3=(END3-START3+STEP3-1)/STEP3;
  localparam integer INPUT_ELEMENTS=D0*D1*D2*D3;
  localparam integer OUTPUT_ELEMENTS=O0*O1*O2*O3;
  reg signed [DATA_WIDTH-1:0] memory [0:INPUT_ELEMENTS-1];
  integer input_index, output_index, c0, c1, c2, c3, source;
  reg loaded;
  assign input_ready = !loaded;
  assign output_valid = loaded;
  always @(*) begin
    c0 = output_index/(O1*O2*O3);
    c1 = (output_index/(O2*O3))%O1;
    c2 = (output_index/O3)%O2;
    c3 = output_index%O3;
    source = (START0+c0*STEP0)*D1*D2*D3 +
             (START1+c1*STEP1)*D2*D3 +
             (START2+c2*STEP2)*D3 + START3+c3*STEP3;
    output_data = memory[source];
  end
  always @(posedge clk) begin
    if (reset) begin input_index<=0; output_index<=0; loaded<=0; end
    else begin
      if (input_valid && input_ready) begin
        memory[input_index] <= input_data;
        if (input_index == INPUT_ELEMENTS-1) begin input_index<=0; loaded<=1; end
        else input_index <= input_index+1;
      end
      if (output_valid && output_ready) begin
        if (output_index == OUTPUT_ELEMENTS-1) begin output_index<=0; loaded<=0; end
        else output_index <= output_index+1;
      end
    end
  end
endmodule
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
