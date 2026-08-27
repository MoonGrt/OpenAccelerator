// Descriptor validation guarantees all IDs, offsets and counts fit their
// generated memories; the external ID remains a stable 16-bit interface.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
// Schema-v2 parameter storage with one implicit stream counter per tensor.
module ParameterStore (
  input  wire               clk,
  input  wire               reset,
  input  wire               accept_enable,
  input  wire               param_valid,
  output wire               param_ready,
  input  wire [15:0]        param_id,
  input  wire signed [31:0] param_data,
  output reg                full,
  output reg signed [31:0]  values [0:OpenAccelDescriptorPkg::OA_PARAM_ELEMENTS-1]
);
  import OpenAccelDescriptorPkg::*;

  reg [31:0] counts [0:OA_PARAM_COUNT-1];
  integer tensor;
  integer selected_id;

  always @(*) begin
    selected_id = param_id < OA_PARAM_COUNT ? param_id : 0;
    full = 1;
    for (tensor = 0; tensor < OA_PARAM_COUNT; tensor = tensor + 1)
      if (counts[tensor] != OA_P_COUNT[tensor])
        full = 0;
  end

  assign param_ready = accept_enable && param_id < OA_PARAM_COUNT &&
                       counts[selected_id] < OA_P_COUNT[selected_id];

  always @(posedge clk) begin
    if (reset) begin
      for (tensor = 0; tensor < OA_PARAM_COUNT; tensor = tensor + 1)
        counts[tensor] <= 0;
    end else if (param_valid && param_ready) begin
      if (OA_P_WIDTH[selected_id] == 1)
        values[OA_P_BASE[selected_id] + counts[selected_id]] <= OA_P_SIGNED[selected_id]
            ? $signed(param_data[7:0])
            : $signed({24'd0, param_data[7:0]});
      else
        values[OA_P_BASE[selected_id] + counts[selected_id]] <= param_data;
      counts[selected_id] <= counts[selected_id] + 1;
    end
  end
endmodule
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
