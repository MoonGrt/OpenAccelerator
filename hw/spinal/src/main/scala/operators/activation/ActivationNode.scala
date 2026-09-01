package operators.activation

import accel.NetworkOpcode
import spinal.core._

/** Bit-exact activation datapath used by generated network mappings.
  *
  * This node follows the network contract's nearest-away rounding and canonical LUT definitions.
  */
final class ActivationNode(
    geluLut: Seq[Int],
    sigmoidLut: Seq[Int],
    tanhLut: Seq[Int],
    siluLut: Seq[Int]
) extends Component {
  val io = new Bundle {
    val opcode = in UInt (8 bits)
    val value = in SInt (32 bits)
    val parameter = in SInt (32 bits)
    val result = out SInt (64 bits)
  }

  private def table(values: Seq[Int]) = {
    require(values.size == 256)
    Vec(values.map(value => S(value, 8 bits)))
  }
  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0, -value, value).resize(64)
    Mux(value < 0, -((magnitude + divisor / 2) / divisor), (magnitude + divisor / 2) / divisor)
      .resize(64)
  }

  private val gelu = table(geluLut)
  private val sigmoid = table(sigmoidLut)
  private val tanh = table(tanhLut)
  private val silu = table(siluLut)
  private val value = io.value.resize(64)
  private val parameter = io.parameter.resize(64)
  private val lutIndex = (io.value(7 downto 0).asUInt + 128).resized
  private val transformed = SInt(64 bits)
  transformed := value

  switch(io.opcode) {
    is(NetworkOpcode.Relu)(transformed := Mux(io.value < 0, S(0, 64 bits), value))
    is(NetworkOpcode.Relu6) {
      transformed := Mux(io.value < 0, S(0, 64 bits), Mux(value > parameter, parameter, value))
    }
    is(NetworkOpcode.Leaky) {
      transformed := Mux(io.value < 0, roundDiv(value * parameter, S(128, 64 bits)), value)
    }
    is(NetworkOpcode.HardSwish) {
      transformed := Mux(
        io.value <= -48,
        S(0, 64 bits),
        Mux(io.value >= 48, value, roundDiv(value * (value + 48), S(96, 64 bits)))
      )
    }
    is(NetworkOpcode.Gelu)(transformed := gelu(lutIndex).resize(64))
    is(NetworkOpcode.Sigmoid)(transformed := sigmoid(lutIndex).resize(64))
    is(NetworkOpcode.Tanh)(transformed := tanh(lutIndex).resize(64))
    is(NetworkOpcode.Silu)(transformed := silu(lutIndex).resize(64))
  }
  io.result := transformed
}
