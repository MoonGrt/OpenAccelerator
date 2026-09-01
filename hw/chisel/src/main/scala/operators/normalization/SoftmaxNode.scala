package operators.normalization

import chisel3._
import chisel3.util._

/** One arithmetic step for the three-pass row Softmax scheduler. */
final class SoftmaxNode extends RawModule {
  val io = IO(new Bundle {
    val sample = Input(SInt(32.W))
    val rowMaximum = Input(SInt(32.W))
    val first = Input(Bool())
    val enabled = Input(Bool())
    val exponential = Input(UInt(16.W))
    val exponentialSum = Input(UInt(64.W))
    val maximumNext = Output(SInt(32.W))
    val sumNext = Output(UInt(64.W))
    val probability = Output(SInt(32.W))
  })

  io.maximumNext := Mux(
    io.first,
    Mux(io.enabled, io.sample, (-128).S),
    Mux(io.enabled && io.sample > io.rowMaximum, io.sample, io.rowMaximum)
  )
  io.sumNext := io.exponentialSum + Mux(io.enabled, io.exponential, 0.U)
  private val denominator = Mux(io.exponentialSum === 0.U, 1.U, io.exponentialSum)
  private val quotient = (io.exponential * 128.U + denominator / 2.U) / denominator
  io.probability := Mux(
    !io.enabled || io.exponentialSum === 0.U,
    0.S,
    Mux(quotient > 127.U, 127.S, quotient.asSInt)
  )
}
