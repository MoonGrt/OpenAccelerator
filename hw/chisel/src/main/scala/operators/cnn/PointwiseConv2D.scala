package operators.cnn

import chisel3._

/** 1x1 pointwise convolution dot product across the input channels. */
class NNPointwiseConv2D(inChannels: Int = 4) extends RawModule {
  private val taps = inChannels
  val input_data = IO(Input(UInt((taps * 8).W)))
  val weight_data = IO(Input(UInt((taps * 8).W)))
  val bias = IO(Input(SInt(32.W)))
  val result = IO(Output(SInt(32.W)))

  val dot = Module(new NNConvDot(taps))
  dot.input_data := input_data; dot.weight_data := weight_data; dot.bias := bias
  result := dot.result
}
