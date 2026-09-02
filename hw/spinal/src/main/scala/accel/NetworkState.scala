package accel

import spinal.core.SpinalEnum

/** Execution phases used by the native SpinalHDL network controller. */
private[accel] object NetworkState extends SpinalEnum {
  val Input = newElement()
  val Dispatch = newElement()
  val Mac = newElement()
  val Copy = newElement()
  val GatherIndex = newElement()
  val MatrixConfig = newElement()
  val MatrixLoadA = newElement()
  val MatrixLoadB = newElement()
  val MatrixStart = newElement()
  val MatrixOutput = newElement()
  val Pool = newElement()
  val Reduce = newElement()
  val LayerNormSum = newElement()
  val LayerNormVariance = newElement()
  val LayerNormOutput = newElement()
  val SoftmaxMax = newElement()
  val SoftmaxSum = newElement()
  val SoftmaxOutput = newElement()
  val Score = newElement()
  val Classification = newElement()
}
