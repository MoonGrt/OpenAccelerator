package operators.cnn

import spinal.core._

/** 1x1 pointwise convolution dot product across the input channels. */
class NNPointwiseConv2D(inChannels: Int = 4) extends Component {
  private val taps = inChannels
  val io = new Bundle {
    val inputData = in Bits(taps * 8 bits)
    val weightData = in Bits(taps * 8 bits)
    val bias = in SInt(32 bits)
    val result = out SInt(32 bits)
  }
  val dot = new NNConvDot(taps)
  dot.io.inputData := io.inputData; dot.io.weightData := io.weightData
  dot.io.bias := io.bias; io.result := dot.io.result
}
