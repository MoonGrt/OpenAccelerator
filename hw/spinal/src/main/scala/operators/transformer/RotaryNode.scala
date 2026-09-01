package operators.transformer

import spinal.core._

/** Combinational arithmetic core for one RoPE even/odd pair. */
class RotaryNode(
    dataWidth: Int = 8,
    accWidth: Int = 32,
    coefficientWidth: Int = 16,
    coefficientFractionBits: Int = 14
) extends Component {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(coefficientWidth >= 2)
  require(coefficientFractionBits >= 1 && coefficientFractionBits < coefficientWidth)
  require(accWidth >= dataWidth + coefficientWidth + 1 && accWidth <= 64)

  val io = new Bundle {
    val inputEven = in SInt (dataWidth bits)
    val inputOdd = in SInt (dataWidth bits)
    val inputCos = in SInt (coefficientWidth bits)
    val inputSin = in SInt (coefficientWidth bits)
    val outputEven = out SInt (dataWidth bits)
    val outputOdd = out SInt (dataWidth bits)
  }

  private def roundAwayAndSaturate(value: SInt): SInt = {
    val magnitude = Mux(value < 0, -value, value)
    val bias = S(BigInt(1) << (coefficientFractionBits - 1), accWidth bits)
    val roundedMagnitude = (magnitude + bias) >> coefficientFractionBits
    val rounded = Mux(value < 0, -roundedMagnitude, roundedMagnitude)
    val maximum = (BigInt(1) << (dataWidth - 1)) - 1
    val minimum = -(BigInt(1) << (dataWidth - 1))
    Mux(
      rounded > maximum,
      S(maximum, dataWidth bits),
      Mux(rounded < minimum, S(minimum, dataWidth bits), rounded.resize(dataWidth))
    )
  }

  private val evenCos = (io.inputEven * io.inputCos).resize(accWidth)
  private val oddSin = (io.inputOdd * io.inputSin).resize(accWidth)
  private val evenSin = (io.inputEven * io.inputSin).resize(accWidth)
  private val oddCos = (io.inputOdd * io.inputCos).resize(accWidth)
  io.outputEven := roundAwayAndSaturate(evenCos - oddSin)
  io.outputOdd := roundAwayAndSaturate(evenSin + oddCos)
}
