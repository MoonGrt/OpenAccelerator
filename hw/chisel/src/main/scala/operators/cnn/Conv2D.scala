package operators.cnn

import chisel3._

/** Standard convolution dot product for one output pixel/channel. */
class NNConv2D(inChannels: Int = 1, kernelSize: Int = 3) extends RawModule {
  private val taps = inChannels * kernelSize * kernelSize
  val input_data = IO(Input(UInt((taps * 8).W)))
  val weight_data = IO(Input(UInt((taps * 8).W)))
  val bias = IO(Input(SInt(32.W)))
  val result = IO(Output(SInt(32.W)))

  val dot = Module(new NNConvDot(taps))
  dot.input_data := input_data; dot.weight_data := weight_data; dot.bias := bias
  result := dot.result
}

/** Shared implementation local to the Chisel backend. */
class NNConvDot(taps: Int = 9) extends RawModule {
  require(taps >= 1)
  val input_data = IO(Input(UInt((taps * 8).W)))
  val weight_data = IO(Input(UInt((taps * 8).W)))
  val bias = IO(Input(SInt(32.W)))
  val result = IO(Output(SInt(32.W)))

  val accumulated = (0 until taps).foldLeft(bias) { (sum, tap) =>
    val lhs = input_data(tap * 8 + 7, tap * 8).asSInt
    val rhs = weight_data(tap * 8 + 7, tap * 8).asSInt
    (sum + (lhs * rhs).pad(32))(31, 0).asSInt
  }
  result := accumulated
}
