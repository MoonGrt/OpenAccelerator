package operators.cnn

import spinal.core._

/** Fully connected dot product for one output neuron. */
class NNFullyConnected(inputs: Int = 4) extends Component {
  val io = new Bundle {
    val inputData = in Bits(inputs * 8 bits)
    val weightData = in Bits(inputs * 8 bits)
    val bias = in SInt(32 bits)
    val result = out SInt(32 bits)
  }
  val dot = new NNConvDot(inputs)
  dot.io.inputData := io.inputData; dot.io.weightData := io.weightData
  dot.io.bias := io.bias; io.result := dot.io.result
}
