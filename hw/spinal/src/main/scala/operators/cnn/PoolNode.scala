package operators.cnn

import accel.NetworkOpcode
import spinal.core._

/** Bit-exact reduction datapath for one pooling window.
  *
  * Address generation and iteration remain in the network scheduler. Keeping the arithmetic in a
  * dedicated component gives structural mappings a visible, reusable pool node while preserving
  * the existing one-sample-per-cycle tensor-memory contract.
  */
final class PoolNode extends Component {
  val io = new Bundle {
    val opcode = in UInt (8 bits)
    val sample = in SInt (32 bits)
    val accumulator = in SInt (64 bits)
    val first = in Bool ()
    val divisor = in SInt (64 bits)
    val next = out SInt (64 bits)
    val result = out SInt (64 bits)
  }

  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0, -value, value).resize(64)
    Mux(
      value < 0,
      -((magnitude + divisor / 2) / divisor),
      (magnitude + divisor / 2) / divisor
    ).resize(64)
  }

  private val sample = io.sample.resize(64)
  private val maximum = Mux(io.first || sample > io.accumulator, sample, io.accumulator)
  private val sum = (io.accumulator + sample).resize(64)
  io.next := Mux(io.opcode === NetworkOpcode.MaxPool, maximum, sum)
  io.result := Mux(
    io.opcode === NetworkOpcode.AvgPool,
    roundDiv(io.next, io.divisor),
    io.next
  )
}
