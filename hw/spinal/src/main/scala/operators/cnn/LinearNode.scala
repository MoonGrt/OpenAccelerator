package operators.cnn

import spinal.core._

/** One bit-exact multiply-accumulate step for a mapped Linear operator.
  *
  * Address generation, tensor traversal, and requantization stay in the network scheduler. The
  * node owns the arithmetic boundary so structural mappings can elaborate one datapath per Linear
  * graph node, while shared mappings elaborate one datapath for the whole operator family.
  */
final class LinearNode(weightWidth: Int = 8, activationWidth: Int = 8) extends Component {
  require(weightWidth == 4 || weightWidth == 8, "weight width must be 4 or 8")
  require(activationWidth >= 1 && activationWidth <= 32, "activation width must be 1 to 32")
  val io = new Bundle {
    val activation = in SInt (32 bits)
    val weight = in SInt (32 bits)
    val bias = in SInt (32 bits)
    val accumulator = in SInt (64 bits)
    val first = in Bool ()
    val next = out SInt (64 bits)
  }

  private val initial = Mux(io.first, io.bias.resize(64), io.accumulator)
  private val activationNarrow = io.activation(activationWidth - 1 downto 0)
  private val weightNarrow = io.weight(weightWidth - 1 downto 0)
  activationNarrow.setName("activation_narrow")
  weightNarrow.setName("weight_narrow")
  io.next := (initial + (activationNarrow * weightNarrow).resize(64)).resize(64)
}
