// Fully connected dot product for one output neuron.
module NNFullyConnected #(
  parameter integer INPUTS = 4
) (
  input  wire [INPUTS*8-1:0] input_data,
  input  wire [INPUTS*8-1:0] weight_data,
  input  wire signed [31:0]   bias,
  output wire signed [31:0]   result
);
  NNConvDot #(.TAPS(INPUTS)) dot (
    .input_data(input_data), .weight_data(weight_data),
    .bias(bias), .result(result)
  );
endmodule
