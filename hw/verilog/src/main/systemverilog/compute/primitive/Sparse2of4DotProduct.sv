// Runtime-selectable dense or canonical structured 2:4 signed dot product.
//
// In sparse mode two weights and their source indices describe a group of four
// dense positions.  A sparse encoding is valid only when index0 < index1;
// invalid encodings contribute no products and return the bias unchanged.
/* verilator lint_off WIDTH */
module Sparse2of4DotProduct #(
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32
) (
  input  wire signed [4*DATA_WIDTH-1:0] lhs,
  input  wire signed [4*DATA_WIDTH-1:0] dense_weights,
  input  wire signed [2*DATA_WIDTH-1:0] sparse_weights,
  input  wire        [3:0]              sparse_indices,
  input  wire                           use_sparse,
  input  wire signed [ACC_WIDTH-1:0]    bias,
  output reg                            pattern_valid,
  output reg  signed [ACC_WIDTH-1:0]    result
);
  integer dense_index;
  reg [1:0] sparse_index0;
  reg [1:0] sparse_index1;
  reg signed [2*DATA_WIDTH-1:0] product;

  always @(*) begin
    sparse_index0 = sparse_indices[1:0];
    sparse_index1 = sparse_indices[3:2];
    pattern_valid = !use_sparse || (sparse_index0 < sparse_index1);
    result = bias;
    product = {2*DATA_WIDTH{1'b0}};

    if (use_sparse) begin
      if (pattern_valid) begin
        product = $signed(lhs[sparse_index0*DATA_WIDTH +: DATA_WIDTH])
            * $signed(sparse_weights[0 +: DATA_WIDTH]);
        result = result + product;
        product = $signed(lhs[sparse_index1*DATA_WIDTH +: DATA_WIDTH])
            * $signed(sparse_weights[DATA_WIDTH +: DATA_WIDTH]);
        result = result + product;
      end
    end else begin
      for (dense_index = 0; dense_index < 4; dense_index = dense_index + 1) begin
        product = $signed(lhs[dense_index*DATA_WIDTH +: DATA_WIDTH])
            * $signed(dense_weights[dense_index*DATA_WIDTH +: DATA_WIDTH]);
        result = result + product;
      end
    end
  end
endmodule
/* verilator lint_on WIDTH */
