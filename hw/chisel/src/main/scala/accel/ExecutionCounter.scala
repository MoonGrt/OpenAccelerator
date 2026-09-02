package accel

import chisel3._

/** Stateless boundary and next-value logic for the network executor counters.
  *
  * The controller retains ownership of when a phase advances. This component
  * centralizes the zero-safe limit rules used by MAC, reduction, normalization,
  * Softmax, copy, and score phases.
  */
final class ExecutionCounter extends Module {
  val io = IO(new Bundle {
    val outputIndex = Input(UInt(32.W))
    val innerIndex = Input(UInt(32.W))
    val outputLimit = Input(UInt(32.W))
    val innerLimit = Input(UInt(32.W))
    val rowLength = Input(UInt(32.W))
    val outputLast = Output(Bool())
    val innerLast = Output(Bool())
    val rowLast = Output(Bool())
    val nextOutput = Output(UInt(32.W))
    val nextInner = Output(UInt(32.W))
  })

  val outputLimit = Mux(io.outputLimit === 0.U, 1.U, io.outputLimit)
  val innerLimit = Mux(io.innerLimit === 0.U, 1.U, io.innerLimit)
  val rowLength = Mux(io.rowLength === 0.U, 1.U, io.rowLength)
  io.outputLast := io.outputIndex === outputLimit - 1.U
  io.innerLast := io.innerIndex === innerLimit - 1.U
  io.rowLast := io.outputIndex % rowLength === rowLength - 1.U
  io.nextOutput := Mux(io.outputLast, 0.U, io.outputIndex + 1.U)
  io.nextInner := Mux(io.innerLast, 0.U, io.innerIndex + 1.U)
}
