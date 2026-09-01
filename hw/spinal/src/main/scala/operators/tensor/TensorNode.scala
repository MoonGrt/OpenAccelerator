package operators.tensor

import accel.NetworkOpcode
import spinal.core._

/** Bit-exact elementwise datapath for statically mapped tensor nodes. */
final class TensorNode extends Component {
  val io = new Bundle {
    val opcode = in UInt (8 bits)
    val input0 = in SInt (32 bits)
    val input1 = in SInt (32 bits)
    val multiplier = in SInt (32 bits)
    val rightShift = in UInt (6 bits)
    val divisor = in SInt (32 bits)
    val shift = in UInt (6 bits)
    val hasShift = in Bool ()
    val result = out SInt (64 bits)
  }

  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0, -value, value).resize(64)
    Mux(value < 0, -((magnitude + divisor / 2) / divisor), (magnitude + divisor / 2) / divisor)
      .resize(64)
  }
  private def requant(value: SInt): SInt = {
    val shifted = roundDiv(value, (U(1, 64 bits) << io.shift).asSInt)
    val multiplied = roundDiv(
      (value * io.multiplier.resize(64)).resize(64),
      (U(1, 64 bits) << io.rightShift).asSInt
    )
    val divided = roundDiv(value, io.divisor.resize(64))
    Mux(io.hasShift, shifted, Mux(io.multiplier > 0, multiplied, Mux(io.divisor > 0, divided, value)))
  }

  private val lhs = io.input0.resize(64)
  private val rhs = io.input1.resize(64)
  private val transformed = SInt(64 bits)
  transformed := lhs
  switch(io.opcode) {
    is(NetworkOpcode.Add)(transformed := lhs + rhs)
    is(NetworkOpcode.Multiply)(transformed := requant((lhs * rhs).resize(64)))
    is(NetworkOpcode.Maximum)(transformed := Mux(io.input0 > io.input1, lhs, rhs))
    is(NetworkOpcode.Minimum)(transformed := Mux(io.input0 < io.input1, lhs, rhs))
    is(NetworkOpcode.Requantize)(transformed := requant(lhs))
  }
  io.result := transformed
}
