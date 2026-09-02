package accel

import chisel3.ChiselEnum

/** Execution phases used by the native Chisel network controller. */
private[accel] object NetworkState extends ChiselEnum {
  val Input = Value
  val Dispatch = Value
  val Mac = Value
  val Copy = Value
  val GatherIndex = Value
  val MatrixConfig = Value
  val MatrixLoadA = Value
  val MatrixLoadB = Value
  val MatrixStart = Value
  val MatrixOutput = Value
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
