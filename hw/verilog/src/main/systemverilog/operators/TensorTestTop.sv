// Elementwise and tensor-layout family used by the component test.
module TensorTestTop (
  input  wire               clk,
  input  wire               reset,
  input  wire signed [7:0]  element_lhs,
  input  wire signed [7:0]  element_rhs,
  input  wire        [1:0]  element_mode,
  output wire signed [31:0] element_result,
  input  wire               concat_a_valid,
  output wire               concat_a_ready,
  input  wire signed [7:0]  concat_a_data,
  input  wire               concat_b_valid,
  output wire               concat_b_ready,
  input  wire signed [7:0]  concat_b_data,
  output wire               concat_output_valid,
  input  wire               concat_output_ready,
  output wire signed [7:0]  concat_output_data,
  input  wire               flatten_input_valid,
  output wire               flatten_input_ready,
  input  wire signed [7:0]  flatten_input_data,
  output wire               flatten_output_valid,
  input  wire               flatten_output_ready,
  output wire signed [7:0]  flatten_output_data,
  input  wire               layout_input_valid,
  output wire               layout_input_ready,
  input  wire signed [7:0]  layout_input_data,
  output wire               layout_output_valid,
  input  wire               layout_output_ready,
  output wire signed [7:0]  layout_output_data,
  input  wire               split_input_valid,
  output wire               split_input_ready,
  input  wire        [7:0]  split_input_data,
  output wire        [1:0]  split_output_valid,
  input  wire        [1:0]  split_output_ready,
  output wire        [15:0] split_output_data
);
  Elementwise elementwise (
    .lhs(element_lhs), .rhs(element_rhs), .mode(element_mode),
    .result(element_result)
  );
  Concat #(.A_ELEMENTS(2), .B_ELEMENTS(3)) concat (
    .clk(clk), .reset(reset),
    .a_valid(concat_a_valid), .a_ready(concat_a_ready), .a_data(concat_a_data),
    .b_valid(concat_b_valid), .b_ready(concat_b_ready), .b_data(concat_b_data),
    .output_valid(concat_output_valid), .output_ready(concat_output_ready),
    .output_data(concat_output_data)
  );
  Flatten flatten (
    .input_valid(flatten_input_valid), .input_ready(flatten_input_ready),
    .input_data(flatten_input_data), .output_valid(flatten_output_valid),
    .output_ready(flatten_output_ready), .output_data(flatten_output_data)
  );
  LayoutConvert #(
    .CHANNELS(2), .HEIGHT(2), .WIDTH(2), .CHW_TO_HWC(1)
  ) layout_convert (
    .clk(clk), .reset(reset),
    .input_valid(layout_input_valid), .input_ready(layout_input_ready),
    .input_data(layout_input_data), .output_valid(layout_output_valid),
    .output_ready(layout_output_ready), .output_data(layout_output_data)
  );
  Split split (
    .clk(clk), .reset(reset),
    .input_valid(split_input_valid), .input_ready(split_input_ready),
    .input_data(split_input_data), .output_valid(split_output_valid),
    .output_ready(split_output_ready), .output_data(split_output_data)
  );
endmodule
