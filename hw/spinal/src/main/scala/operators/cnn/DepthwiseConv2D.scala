package operators.cnn

import spinal.core._

/** Depthwise convolution dot product for one channel and output pixel. */
class DepthwiseConv2D(kernelSize: Int = 3) extends Component {
  private val taps = kernelSize * kernelSize
  val io = new Bundle {
    val inputData = in Bits (taps * 8 bits)
    val weightData = in Bits (taps * 8 bits)
    val bias = in SInt (32 bits)
    val result = out SInt (32 bits)
  }
  val dot = new ConvDot(taps)
  dot.io.inputData := io.inputData; dot.io.weightData := io.weightData
  dot.io.bias := io.bias; io.result := dot.io.result
}
