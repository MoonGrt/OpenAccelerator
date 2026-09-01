package operators.normalization

import spinal.core._

/** One arithmetic step for the three-pass row Softmax scheduler. */
final class SoftmaxNode extends Component {
  val io = new Bundle {
    val sample = in SInt (32 bits)
    val rowMaximum = in SInt (32 bits)
    val first = in Bool ()
    val enabled = in Bool ()
    val exponential = in UInt (16 bits)
    val exponentialSum = in UInt (64 bits)
    val maximumNext = out SInt (32 bits)
    val sumNext = out UInt (64 bits)
    val probability = out SInt (32 bits)
  }

  io.maximumNext := Mux(
    io.first,
    Mux(io.enabled, io.sample, S(-128, 32 bits)),
    Mux(io.enabled && io.sample > io.rowMaximum, io.sample, io.rowMaximum)
  )
  io.sumNext := io.exponentialSum + Mux(io.enabled, io.exponential, U(0, 16 bits))
  private val denominator = Mux(io.exponentialSum === 0, U(1, 64 bits), io.exponentialSum)
  private val quotient = (io.exponential * 128 + denominator / 2) / denominator
  io.probability := Mux(
    !io.enabled || io.exponentialSum === 0,
    S(0, 32 bits),
    Mux(quotient > 127, S(127, 32 bits), quotient.asSInt.resize(32))
  )
}
