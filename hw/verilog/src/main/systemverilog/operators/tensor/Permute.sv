// Buffered rank-4 row-major permutation; dimensions of one cover ranks 1..3.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
module Permute #(
  parameter integer D0=1, D1=1, D2=1, D3=1,
  parameter integer ORDER0=0, ORDER1=1, ORDER2=2, ORDER3=3,
  parameter integer DATA_WIDTH=8
) (
  input wire clk, input wire reset,
  input wire input_valid, output wire input_ready,
  input wire signed [DATA_WIDTH-1:0] input_data,
  output wire output_valid, input wire output_ready,
  output reg signed [DATA_WIDTH-1:0] output_data
);
  localparam integer ELEMENTS=D0*D1*D2*D3;
  reg signed [DATA_WIDTH-1:0] memory [0:ELEMENTS-1];
  integer dims [0:3]; integer order [0:3]; integer out_dims [0:3];
  integer input_index, output_index, out_coord [0:3], in_coord [0:3], source;
  reg loaded;
  assign input_ready = !loaded;
  assign output_valid = loaded;
  always @(*) begin
    dims[0]=D0; dims[1]=D1; dims[2]=D2; dims[3]=D3;
    order[0]=ORDER0; order[1]=ORDER1; order[2]=ORDER2; order[3]=ORDER3;
    out_dims[0]=dims[ORDER0]; out_dims[1]=dims[ORDER1];
    out_dims[2]=dims[ORDER2]; out_dims[3]=dims[ORDER3];
    out_coord[0]=output_index/(out_dims[1]*out_dims[2]*out_dims[3]);
    out_coord[1]=(output_index/(out_dims[2]*out_dims[3]))%out_dims[1];
    out_coord[2]=(output_index/out_dims[3])%out_dims[2];
    out_coord[3]=output_index%out_dims[3];
    in_coord[0]=0; in_coord[1]=0; in_coord[2]=0; in_coord[3]=0;
    in_coord[order[0]]=out_coord[0]; in_coord[order[1]]=out_coord[1];
    in_coord[order[2]]=out_coord[2]; in_coord[order[3]]=out_coord[3];
    source=in_coord[0]*D1*D2*D3+in_coord[1]*D2*D3+in_coord[2]*D3+in_coord[3];
    output_data=memory[source];
  end
  always @(posedge clk) begin
    if (reset) begin input_index<=0; output_index<=0; loaded<=0; end
    else begin
      if (input_valid && input_ready) begin
        memory[input_index] <= input_data;
        if (input_index == ELEMENTS-1) begin input_index<=0; loaded<=1; end
        else input_index <= input_index+1;
      end
      if (output_valid && output_ready) begin
        if (output_index == ELEMENTS-1) begin output_index<=0; loaded<=0; end
        else output_index <= output_index+1;
      end
    end
  end
endmodule
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
