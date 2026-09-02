// Decode one IR opcode into the execution family used by the generic network
// scheduler.  This module intentionally contains no counters or descriptor
// state: backend-specific controllers remain free to schedule a family with a
// scalar datapath or a parallel engine.
module NetworkDispatcher (
  input  wire [31:0] opcode,
  output reg        linear,
  output reg        matrix,
  output reg        convolution,
  output reg        pooling,
  output reg        reduction,
  output reg        normalization,
  output reg        softmax,
  output reg        zero_copy
);
  import OpenAccelOpcodePkg::*;

  always @* begin
    linear = 1'b0;
    matrix = 1'b0;
    convolution = 1'b0;
    pooling = 1'b0;
    reduction = 1'b0;
    normalization = 1'b0;
    softmax = 1'b0;
    zero_copy = 1'b0;

    case (opcode)
      OP_LINEAR: linear = 1'b1;
      OP_MATMUL: matrix = 1'b1;
      OP_CONV, OP_DEPTH, OP_POINT: convolution = 1'b1;
      OP_MAX_POOL, OP_AVG_POOL: pooling = 1'b1;
      OP_GLOBAL_AVG, OP_REDUCE_MEAN, OP_REDUCE_SUM, OP_REDUCE_MAX:
        reduction = 1'b1;
      OP_LAYER_NORM, OP_AFFINE_LAYER_NORM, OP_RMS_NORM: normalization = 1'b1;
      OP_SOFTMAX, OP_MASKED_SOFTMAX: softmax = 1'b1;
      OP_IDENTITY, OP_FLATTEN, OP_RESHAPE: zero_copy = 1'b1;
      default: begin end
    endcase
  end
endmodule
