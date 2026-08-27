package accel

import chisel3._

/** Typed internal form of the stable `OpenAccelNetwork` stream interface.
  *
  * The public wrapper converts these camelCase names to the flat snake_case ABI consumed by
  * Verilator. Keeping the core interface typed prevents ABI spelling from leaking into the
  * controller implementation.
  */
private[accel] final class NetworkInterface extends Bundle {
  val enable = Input(Bool())

  val paramValid = Input(Bool())
  val paramReady = Output(Bool())
  val paramId = Input(UInt(16.W))
  val paramData = Input(SInt(32.W))

  val inputValid = Input(Bool())
  val inputReady = Output(Bool())
  val inputData = Input(SInt(8.W))

  val scoreValid = Output(Bool())
  val scoreReady = Input(Bool())
  val scoreIndex = Output(UInt(16.W))
  val scoreData = Output(SInt(32.W))

  val classValid = Output(Bool())
  val classReady = Input(Bool())
  val classData = Output(UInt(16.W))
}
