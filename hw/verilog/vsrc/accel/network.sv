// Config-generated network shell. The current committed configuration is LeNet-5.
module OpenAccelNetwork (
  input  wire               clk,
  input  wire               reset,
  input  wire               enable,
  input  wire               param_valid,
  output wire               param_ready,
  input  wire [1:0]         param_kind,
  input  wire signed [31:0] param_data,
  input  wire               input_valid,
  output wire               input_ready,
  input  wire signed [7:0]  input_data,
  output wire               score_valid,
  input  wire               score_ready,
  output wire [15:0]        score_index,
  output wire signed [31:0] score_data,
  output wire               class_valid,
  input  wire               class_ready,
  output wire [15:0]        class_data
);
  localparam PARAM_KERNEL = 2'd0;
  localparam PARAM_WEIGHT = 2'd1;
  localparam PARAM_BIAS   = 2'd2;
  localparam PARAM_SHIFT  = 2'd3;

  wire kernel_ready;
  wire weight_ready;
  wire bias_ready;
  wire shift_ready;
  wire [3:0] legacy_score_index;
  wire [3:0] legacy_class;

  assign param_ready = param_kind == PARAM_KERNEL ? kernel_ready :
                       param_kind == PARAM_WEIGHT ? weight_ready :
                       param_kind == PARAM_BIAS   ? bias_ready : shift_ready;
  assign score_index = {12'd0, legacy_score_index};
  assign class_data = {12'd0, legacy_class};

  LeNet5 network (
    .clk(clk), .reset(reset), .EN(enable),
    .kernel_valid(param_valid && param_kind == PARAM_KERNEL),
    .kernel_ready(kernel_ready), .kernel_data(param_data[7:0]),
    .weight_valid(param_valid && param_kind == PARAM_WEIGHT),
    .weight_ready(weight_ready), .weight_data(param_data[7:0]),
    .bias_valid(param_valid && param_kind == PARAM_BIAS),
    .bias_ready(bias_ready), .bias_data(param_data),
    .shift_valid(param_valid && param_kind == PARAM_SHIFT),
    .shift_ready(shift_ready), .shift_data(param_data[5:0]),
    .input_valid(input_valid), .input_ready(input_ready), .input_data(input_data),
    .score_valid(score_valid), .score_ready(score_ready),
    .score_index(legacy_score_index), .score_data(score_data),
    .output_valid(class_valid), .output_ready(class_ready),
    .output_payload(legacy_class)
  );
endmodule
