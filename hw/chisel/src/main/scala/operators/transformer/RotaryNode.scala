package operators.transformer

import chisel3._

/** Combinational arithmetic core for one RoPE even/odd pair. */
class RotaryNode(
    dataWidth: Int = 8,
    accWidth: Int = 32,
    coefficientWidth: Int = 16,
    coefficientFractionBits: Int = 14
) extends Module {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(coefficientWidth >= 2)
  require(coefficientFractionBits >= 1 && coefficientFractionBits < coefficientWidth)
  require(accWidth >= dataWidth + coefficientWidth + 1 && accWidth <= 64)

  val io = IO(new Bundle {
    val inputEven = Input(SInt(dataWidth.W))
    val inputOdd = Input(SInt(dataWidth.W))
    val inputCos = Input(SInt(coefficientWidth.W))
    val inputSin = Input(SInt(coefficientWidth.W))
    val outputEven = Output(SInt(dataWidth.W))
    val outputOdd = Output(SInt(dataWidth.W))
  })

  private def roundAwayAndSaturate(value: SInt): SInt = {
    val magnitude = Mux(value < 0.S, -value, value)
    val bias = (BigInt(1) << (coefficientFractionBits - 1)).S(accWidth.W)
    val roundedMagnitude = (magnitude + bias) >> coefficientFractionBits
    val rounded = Mux(value < 0.S, -roundedMagnitude, roundedMagnitude)
    val maximum = ((BigInt(1) << (dataWidth - 1)) - 1).S(accWidth.W)
    val minimum = (-(BigInt(1) << (dataWidth - 1))).S(accWidth.W)
    Mux(
      rounded > maximum,
      maximum(dataWidth - 1, 0).asSInt,
      Mux(
        rounded < minimum,
        minimum(dataWidth - 1, 0).asSInt,
        rounded(dataWidth - 1, 0).asSInt
      )
    )
  }

  private val evenCos = (io.inputEven * io.inputCos).pad(accWidth)
  private val oddSin = (io.inputOdd * io.inputSin).pad(accWidth)
  private val evenSin = (io.inputEven * io.inputSin).pad(accWidth)
  private val oddCos = (io.inputOdd * io.inputCos).pad(accWidth)
  io.outputEven := roundAwayAndSaturate(evenCos - oddSin)
  io.outputOdd := roundAwayAndSaturate(evenSin + oddCos)
}
