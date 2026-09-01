package operators.transformer

import spinal.core._

/** Pair-wise rotary position embedding for signed fixed-point tensors.
  *
  * Input/output data is signed (the network path uses int8 Q4). Cosine and
  * sine are signed Q1.14 by default. A one-entry elastic output register keeps
  * both results stable under backpressure and accepts one pair per cycle.
  */
class RotaryPositionEmbedding(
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
    val inputValid = in Bool ()
    val inputReady = out Bool ()
    val inputEven = in SInt (dataWidth bits)
    val inputOdd = in SInt (dataWidth bits)
    val inputCos = in SInt (coefficientWidth bits)
    val inputSin = in SInt (coefficientWidth bits)
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputEven = out SInt (dataWidth bits)
    val outputOdd = out SInt (dataWidth bits)
  }

  private val core = new RotaryNode(dataWidth, accWidth, coefficientWidth, coefficientFractionBits)
  core.io.inputEven := io.inputEven
  core.io.inputOdd := io.inputOdd
  core.io.inputCos := io.inputCos
  core.io.inputSin := io.inputSin

  private val valid = Reg(Bool()) init False
  private val even = Reg(SInt(dataWidth bits)) init 0
  private val odd = Reg(SInt(dataWidth bits)) init 0

  io.inputReady := !valid || io.outputReady
  io.outputValid := valid
  io.outputEven := even
  io.outputOdd := odd

  when(io.inputReady) {
    valid := io.inputValid
    when(io.inputValid) {
      even := core.io.outputEven
      odd := core.io.outputOdd
    }
  }
}
