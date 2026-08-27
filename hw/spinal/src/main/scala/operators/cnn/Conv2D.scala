package operators.cnn

import spinal.core._

/** Standard convolution dot product for one output pixel/channel. */
class Conv2D(inChannels: Int = 1, kernelSize: Int = 3) extends Component {
  private val taps = inChannels * kernelSize * kernelSize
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

/** Shared implementation local to the SpinalHDL backend. */
class ConvDot(taps: Int = 9) extends Component {
  require(taps >= 1)
  val io = new Bundle {
    val inputData = in Bits (taps * 8 bits)
    val weightData = in Bits (taps * 8 bits)
    val bias = in SInt (32 bits)
    val result = out SInt (32 bits)
  }

  var accumulated: SInt = io.bias
  for (tap <- 0 until taps) {
    val lhs = io.inputData(tap * 8 + 7 downto tap * 8).asSInt
    val rhs = io.weightData(tap * 8 + 7 downto tap * 8).asSInt
    accumulated = (accumulated + (lhs * rhs).resize(32)).resize(32)
  }
  io.result := accumulated
}
