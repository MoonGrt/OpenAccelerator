package operators.cnn

import accel.NetworkOpcode
import chisel3._

/** Bit-exact reduction datapath for one pooling window.
  *
  * Address generation and iteration remain in the network scheduler. Keeping the arithmetic in a
  * dedicated component gives structural mappings a visible, reusable pool node while preserving
  * the existing one-sample-per-cycle tensor-memory contract.
  */
final class PoolNode extends RawModule {
  val io = IO(new Bundle {
    val opcode = Input(UInt(8.W))
    val sample = Input(SInt(32.W))
    val accumulator = Input(SInt(64.W))
    val first = Input(Bool())
    val divisor = Input(SInt(64.W))
    val next = Output(SInt(64.W))
    val result = Output(SInt(64.W))
  })

  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0.S, -value, value)
    Mux(
      value < 0.S,
      -((magnitude + divisor / 2.S) / divisor),
      (magnitude + divisor / 2.S) / divisor
    )
  }

  private val sample = io.sample.pad(64)
  private val maximum = Mux(io.first || sample > io.accumulator, sample, io.accumulator)
  private val sum = io.accumulator + sample
  io.next := Mux(io.opcode === NetworkOpcode.MaxPool.U, maximum, sum)
  io.result := Mux(
    io.opcode === NetworkOpcode.AvgPool.U,
    roundDiv(io.next, io.divisor),
    io.next
  )
}
