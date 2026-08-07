package operators.cnn

import chisel3._

/** Depthwise convolution dot product for one channel and output pixel. */
class NNDepthwiseConv2D(kernelSize: Int = 3) extends RawModule {
  private val taps = kernelSize * kernelSize
  val input_data = IO(Input(UInt((taps * 8).W)))
  val weight_data = IO(Input(UInt((taps * 8).W)))
  val bias = IO(Input(SInt(32.W)))
  val result = IO(Output(SInt(32.W)))

  val dot = Module(new NNConvDot(taps))
  dot.input_data := input_data; dot.weight_data := weight_data; dot.bias := bias
  result := dot.result
}
