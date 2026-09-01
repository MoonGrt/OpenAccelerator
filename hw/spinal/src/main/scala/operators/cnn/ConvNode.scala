package operators.cnn

import spinal.core._

/** One bit-exact MAC step for standard, grouped, depthwise, and pointwise convolution. */
final class ConvNode extends Component {
  val io = new Bundle {
    val sample = in SInt (32 bits)
    val weight = in SInt (32 bits)
    val bias = in SInt (32 bits)
    val accumulator = in SInt (64 bits)
    val first = in Bool ()
    val sampleValid = in Bool ()
    val next = out SInt (64 bits)
  }

  private val initial = Mux(io.first, io.bias.resize(64), io.accumulator)
  private val sample = Mux(io.sampleValid, io.sample, S(0, 32 bits))
  io.next := (initial + (sample * io.weight).resize(64)).resize(64)
}
