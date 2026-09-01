package operators.norm

import spinal.core._

/** Fixed-length integer root-mean-square normalization with per-element Q6 scale.
  *
  * Samples and their matching gamma values are captured together. The output
  * therefore remains stable while downstream applies backpressure.
  */
class RMSNorm(
    elements: Int = 4,
    dataWidth: Int = 8,
    accWidth: Int = 32,
    outputScale: Int = 16,
    gammaFractionBits: Int = 6
) extends Component {
  require(elements >= 1)
  require(dataWidth >= 4 && dataWidth <= 16)
  require(accWidth >= 2 * dataWidth && accWidth <= 64)
  require(outputScale >= 1 && gammaFractionBits >= 1)

  private val indexWidth = math.max(1, log2Up(elements))
  private val rootWidth = (accWidth + 1) / 2

  val io = new Bundle {
    val inputValid = in Bool ()
    val inputReady = out Bool ()
    val inputData = in SInt (dataWidth bits)
    val inputGamma = in SInt (dataWidth bits)
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputData = out SInt (dataWidth bits)
  }

  private val loading = Reg(Bool()) init True
  private val index = Reg(UInt(indexWidth bits)) init 0
  private val samples = Vec(Reg(SInt(dataWidth bits)), elements)
  private val gammas = Vec(Reg(SInt(dataWidth bits)), elements)
  private val squareSum = Reg(UInt(accWidth bits)) init 0
  private val denominator = Reg(UInt(rootWidth bits)) init 1

  private def integerSqrt(value: UInt): UInt = {
    var root = U(0, rootWidth bits)
    for (bit <- (rootWidth - 1) to 0 by -1) {
      val trial = root | (U(1, rootWidth bits) |<< bit)
      root = Mux((trial * trial) <= value, trial, root)
    }
    root
  }

  private def roundAway(value: SInt, shift: Int): SInt = {
    val magnitude = Mux(value < 0, -value, value)
    val rounded = (magnitude + S(BigInt(1) << (shift - 1), value.getWidth bits)) >> shift
    Mux(value < 0, -rounded, rounded)
  }

  private def saturate(value: SInt): SInt = {
    val maximum = (BigInt(1) << (dataWidth - 1)) - 1
    val minimum = -(BigInt(1) << (dataWidth - 1))
    Mux(
      value > maximum,
      S(maximum, dataWidth bits),
      Mux(value < minimum, S(minimum, dataWidth bits), value.resize(dataWidth))
    )
  }

  private val extendedInput = io.inputData.resize(accWidth)
  private val inputSquare = (extendedInput * extendedInput).resize(accWidth).asUInt
  private val squareSumNext = squareSum + inputSquare
  private val meanSquareNext = squareSumNext / elements
  private val nextRoot = integerSqrt(meanSquareNext)

  private val sample = samples(index).resize(accWidth)
  private val normalized = sample * outputScale / denominator.asSInt
  private val scaled = roundAway(normalized * gammas(index).resize(accWidth), gammaFractionBits)

  io.inputReady := loading
  io.outputValid := !loading
  io.outputData := saturate(scaled)

  when(loading) {
    when(io.inputValid && io.inputReady) {
      samples(index) := io.inputData
      gammas(index) := io.inputGamma
      when(index === elements - 1) {
        denominator := Mux(nextRoot === 0, U(1, rootWidth bits), nextRoot)
        squareSum := 0
        index := 0
        loading := False
      }.otherwise {
        squareSum := squareSumNext
        index := index + 1
      }
    }
  }.elsewhen(io.outputValid && io.outputReady) {
    when(index === elements - 1) {
      index := 0
      loading := True
    }.otherwise {
      index := index + 1
    }
  }
}
