package operators.reduction

import accel.NetworkOpcode
import chisel3._

/** Bit-exact sum/mean/maximum datapath used by network mappings. */
final class ReductionNode extends RawModule {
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
  io.next := Mux(io.opcode === NetworkOpcode.ReduceMax.U, maximum, sum)
  io.result := Mux(
    io.opcode === NetworkOpcode.Gap.U || io.opcode === NetworkOpcode.Mean.U,
    roundDiv(io.next, io.divisor),
    io.next
  )
}
