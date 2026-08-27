package accel

import chisel3.ChiselEnum

/** Numeric opcodes emitted by the backend-neutral IR compiler.
  *
  * Keep these values synchronized with `sw/runtime/opcodes.py`. Grouping the constants by operator
  * family makes the dispatch rules in [[OpenAccelNetwork]] easier to review.
  */
private[accel] object NetworkOpcode {
  // Convolution family.
  val Conv = 1
  val Depthwise = 2
  val Pointwise = 3

  // Views and activation functions.
  val Identity = 4
  val Relu = 5
  val Relu6 = 6
  val Leaky = 7
  val HardSwish = 8
  val Gelu = 9

  // Pooling, dense, and normalization operators.
  val MaxPool = 10
  val AvgPool = 11
  val Gap = 12
  val Flatten = 13
  val Linear = 14
  val LayerNorm = 15
  val Reshape = 16
  val Permute = 17

  // DAG and Transformer operators.
  val Add = 18
  val ParameterAdd = 19
  val MatMul = 20
  val Requantize = 21
  val Softmax = 22
  val Mean = 23
  val AffineLayerNorm = 24
  val Concat = 25

  // Extended component-library operators.
  val BatchNorm = 26
  val Sigmoid = 27
  val Tanh = 28
  val Silu = 29
  val Multiply = 30
  val Maximum = 31
  val Minimum = 32
  val ReduceSum = 33
  val ReduceMax = 34
  val Pad2D = 35
  val Slice = 36
  val Resize = 37
}

/** Execution phases shared by every generated network. */
private[accel] object NetworkState extends ChiselEnum {
  val Input = Value
  val Dispatch = Value
  val Mac = Value
  val Copy = Value
  val Pool = Value
  val Reduce = Value
  val LayerNormSum = Value
  val LayerNormVariance = Value
  val LayerNormOutput = Value
  val SoftmaxMax = Value
  val SoftmaxSum = Value
  val SoftmaxOutput = Value
  val Score = Value
  val Classification = Value
}
