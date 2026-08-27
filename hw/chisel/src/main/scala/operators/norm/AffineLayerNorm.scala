package operators.norm

import chisel3._
import chisel3.util._

/** Fixed-length integer LayerNorm followed by Q6 gamma and Q4 beta. */
class AffineLayerNorm(
    elements: Int = 4,
    dataWidth: Int = 8,
    accWidth: Int = 32,
    outputScale: Int = 16
) extends Module {
  require(elements >= 1 && dataWidth >= 4 && dataWidth <= 16 && accWidth >= 16)
  private val indexWidth = math.max(1, log2Ceil(elements))
  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val inputReady = Output(Bool())
    val inputData = Input(SInt(dataWidth.W))
    val gamma = Input(SInt(dataWidth.W))
    val beta = Input(SInt(dataWidth.W))
    val outputValid = Output(Bool())
    val outputReady = Input(Bool())
    val outputData = Output(SInt(dataWidth.W))
  })

  val sLoad :: sVariance :: sOutput :: Nil = Enum(3)
  val state = RegInit(sLoad)
  val memory = Reg(Vec(elements, SInt(dataWidth.W)))
  val index = RegInit(0.U(indexWidth.W))
  val sum = RegInit(0.S(accWidth.W))
  val mean = RegInit(0.S(accWidth.W))
  val varianceSum = RegInit(0.U(accWidth.W))
  val denominator = RegInit(1.U((accWidth / 2).W))
  val sumNext = sum + io.inputData.pad(accWidth)
  val difference = memory(index).pad(accWidth) - mean
  val square = (difference * difference)(accWidth - 1, 0).asUInt
  val varianceNext = varianceSum + square
  val variance = varianceNext / elements.U

  private def integerSqrt(value: UInt): UInt = {
    var root = 0.U((accWidth / 2).W)
    for (bit <- (accWidth / 2 - 1) to 0 by -1) {
      val trial = root | (1.U((accWidth / 2).W) << bit)
      root = Mux(trial * trial <= value, trial, root)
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

  val normalized = difference * outputScale.S / denominator.zext
  val affine = roundAway(normalized * io.gamma, 6) + io.beta
  io.inputReady := state === sLoad
  io.outputValid := state === sOutput
  io.outputData := saturate(affine)

  switch(state) {
    is(sLoad) {
      when(io.inputValid && io.inputReady) {
        memory(index) := io.inputData
        when(index === (elements - 1).U) {
          mean := sumNext / elements.S
          sum := 0.S
          index := 0.U
          varianceSum := 0.U
          state := sVariance
        }.otherwise {
          sum := sumNext
          index := index + 1.U
        }
      }
    }
    is(sVariance) {
      when(index === (elements - 1).U) {
        val root = integerSqrt(variance)
        denominator := Mux(root === 0.U, 1.U, root)
        varianceSum := 0.U
        index := 0.U
        state := sOutput
      }.otherwise {
        varianceSum := varianceNext
        index := index + 1.U
      }
    }
    is(sOutput) {
      when(io.outputValid && io.outputReady) {
        when(index === (elements - 1).U) {
          index := 0.U
          state := sLoad
        }.otherwise {
          index := index + 1.U
        }
      }
    }
  }
}
