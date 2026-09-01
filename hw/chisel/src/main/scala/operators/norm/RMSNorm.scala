package operators.norm

import chisel3._
import chisel3.util._

/** Fixed-length integer root-mean-square normalization with per-element Q6 scale.
  *
  * Each input transfer captures one signed sample and its matching `gamma` value.
  * After `elements` transfers, the component emits the normalized vector in the
  * same order. The denominator is `max(1, floor(sqrt(mean(x * x))))` and the
  * result is rounded away from zero after applying gamma, then saturated.
  */
class RMSNorm(
    elements: Int = 4,
    dataWidth: Int = 8,
    accWidth: Int = 32,
    outputScale: Int = 16,
    gammaFractionBits: Int = 6
) extends Module {
  require(elements >= 1)
  require(dataWidth >= 4 && dataWidth <= 16)
  require(accWidth >= 2 * dataWidth && accWidth <= 64)
  require(outputScale >= 1 && gammaFractionBits >= 1)

  private val indexWidth = math.max(1, log2Ceil(elements))
  private val rootWidth = (accWidth + 1) / 2

  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val inputReady = Output(Bool())
    val inputData = Input(SInt(dataWidth.W))
    val inputGamma = Input(SInt(dataWidth.W))
    val outputValid = Output(Bool())
    val outputReady = Input(Bool())
    val outputData = Output(SInt(dataWidth.W))
  })

  private val loading = RegInit(true.B)
  private val index = RegInit(0.U(indexWidth.W))
  private val samples = Reg(Vec(elements, SInt(dataWidth.W)))
  private val gammas = Reg(Vec(elements, SInt(dataWidth.W)))
  private val squareSum = RegInit(0.U(accWidth.W))
  private val denominator = RegInit(1.U(rootWidth.W))

  private def integerSqrt(value: UInt): UInt = {
    var root = 0.U(rootWidth.W)
    for (bit <- (rootWidth - 1) to 0 by -1) {
      val trial = root | (1.U(rootWidth.W) << bit)
      root = Mux((trial * trial) <= value, trial, root)
    }
    root
  }

  private def roundAway(value: SInt, shift: Int): SInt = {
    val magnitude = Mux(value < 0.S, -value, value)
    val rounded = (magnitude + (BigInt(1) << (shift - 1)).S) >> shift
    Mux(value < 0.S, -rounded, rounded)
  }

  private def saturate(value: SInt): SInt = {
    val maximum = ((BigInt(1) << (dataWidth - 1)) - 1).S
    val minimum = -(BigInt(1) << (dataWidth - 1)).S
    Mux(
      value > maximum,
      maximum(dataWidth - 1, 0).asSInt,
      Mux(value < minimum, minimum(dataWidth - 1, 0).asSInt, value(dataWidth - 1, 0).asSInt)
    )
  }

  private val extendedInput = io.inputData.pad(accWidth)
  private val inputSquare = (extendedInput * extendedInput)(accWidth - 1, 0).asUInt
  private val squareSumNext = squareSum + inputSquare
  private val meanSquareNext = squareSumNext / elements.U
  private val nextRoot = integerSqrt(meanSquareNext)

  private val sample = samples(index).pad(accWidth)
  private val normalized = sample * outputScale.S / denominator.zext
  private val scaled = roundAway(normalized * gammas(index).pad(accWidth), gammaFractionBits)

  io.inputReady := loading
  io.outputValid := !loading
  io.outputData := saturate(scaled)

  when(loading) {
    when(io.inputValid && io.inputReady) {
      samples(index) := io.inputData
      gammas(index) := io.inputGamma
      when(index === (elements - 1).U) {
        denominator := Mux(nextRoot === 0.U, 1.U, nextRoot)
        squareSum := 0.U
        index := 0.U
        loading := false.B
      }.otherwise {
        squareSum := squareSumNext
        index := index + 1.U
      }
    }
  }.elsewhen(io.outputValid && io.outputReady) {
    when(index === (elements - 1).U) {
      index := 0.U
      loading := true.B
    }.otherwise {
      index := index + 1.U
    }
  }
}
