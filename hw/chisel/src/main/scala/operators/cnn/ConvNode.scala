package operators.cnn

import chisel3._

/** One bit-exact MAC step for standard, grouped, depthwise, and pointwise convolution. */
final class ConvNode extends RawModule {
  val io = IO(new Bundle {
    val sample = Input(SInt(32.W))
    val weight = Input(SInt(32.W))
    val bias = Input(SInt(32.W))
    val accumulator = Input(SInt(64.W))
    val first = Input(Bool())
    val sampleValid = Input(Bool())
    val next = Output(SInt(64.W))
  })

  private val initial = Mux(io.first, io.bias.pad(64), io.accumulator)
  private val sample = Mux(io.sampleValid, io.sample, 0.S)
  io.next := initial + (sample.pad(64) * io.weight.pad(64))(63, 0).asSInt
}
