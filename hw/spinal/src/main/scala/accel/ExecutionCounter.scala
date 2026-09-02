package accel

import spinal.core._

/** Stateless boundary and next-value logic for the network executor counters.
  *
  * The controller retains ownership of when a phase advances. This component
  * centralizes the zero-safe limit rules used by MAC, reduction, normalization,
  * Softmax, copy, and score phases.
  */
final class ExecutionCounter extends Component {
  val io = new Bundle {
    val outputIndex = in UInt (32 bits)
    val innerIndex = in UInt (32 bits)
    val outputLimit = in UInt (32 bits)
    val innerLimit = in UInt (32 bits)
    val rowLength = in UInt (32 bits)
    val outputLast = out Bool ()
    val innerLast = out Bool ()
    val rowLast = out Bool ()
    val nextOutput = out UInt (32 bits)
    val nextInner = out UInt (32 bits)
  }

  val outputLimit = Mux(io.outputLimit === 0, U(1, 32 bits), io.outputLimit)
  val innerLimit = Mux(io.innerLimit === 0, U(1, 32 bits), io.innerLimit)
  val rowLength = Mux(io.rowLength === 0, U(1, 32 bits), io.rowLength)
  io.outputLast := io.outputIndex === outputLimit - 1
  io.innerLast := io.innerIndex === innerLimit - 1
  io.rowLast := io.outputIndex % rowLength === rowLength - 1
  io.nextOutput := Mux(io.outputLast, U(0, 32 bits), io.outputIndex + 1)
  io.nextInner := Mux(io.innerLast, U(0, 32 bits), io.innerIndex + 1)
}
