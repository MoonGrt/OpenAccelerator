module StreamArbiter #(parameter integer DATA_WIDTH=8, parameter integer INPUTS=2) (
  input wire [INPUTS-1:0] input_valid,
  output reg [INPUTS-1:0] input_ready,
  input wire [INPUTS*DATA_WIDTH-1:0] input_data,
  output reg output_valid, input wire output_ready,
  output reg [DATA_WIDTH-1:0] output_data
);
  integer port; reg selected;
  always @(*) begin
    input_ready=0; output_valid=0; output_data=0; selected=0;
    for (port=0;port<INPUTS;port=port+1) if (!selected && input_valid[port]) begin
      selected=1; output_valid=1; output_data=input_data[port*DATA_WIDTH +: DATA_WIDTH]; input_ready[port]=output_ready;
    end
  end
endmodule
