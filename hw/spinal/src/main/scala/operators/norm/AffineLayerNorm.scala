package operators.norm

import spinal.core._

/** Fixed-length integer LayerNorm followed by Q6 gamma and Q4 beta. */
class AffineLayerNorm(
    elements: Int = 4,
    dataWidth: Int = 8,
    accWidth: Int = 32,
    outputScale: Int = 16
) extends Component {
  require(elements >= 1 && dataWidth >= 4 && dataWidth <= 16 && accWidth >= 16)
  private val indexWidth = math.max(1, log2Up(elements))
  val io = new Bundle {
    val inputValid = in Bool ()
    val inputReady = out Bool ()
    val inputData = in SInt (dataWidth bits)
    val gamma = in SInt (dataWidth bits)
    val beta = in SInt (dataWidth bits)
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputData = out SInt (dataWidth bits)
  }

  object State extends SpinalEnum { val load, variance, output = newElement() }
  val state = Reg(State()) init (State.load)
  val memory = Vec(Reg(SInt(dataWidth bits)), elements)
  val index = Reg(UInt(indexWidth bits)) init 0
  val sum = Reg(SInt(accWidth bits)) init 0
  val mean = Reg(SInt(accWidth bits)) init 0
  val varianceSum = Reg(UInt(accWidth bits)) init 0
  val denominator = Reg(UInt((accWidth / 2) bits)) init 1
  val sumNext = (sum + io.inputData.resize(accWidth)).resize(accWidth)
  val difference = (memory(index).resize(accWidth) - mean).resize(accWidth)
  val square = (difference * difference).resize(accWidth).asUInt
  val varianceNext = (varianceSum + square).resize(accWidth)
  val variance = varianceNext / elements

  private def integerSqrt(value: UInt): UInt = {
    var root = U(0, (accWidth / 2) bits)
    for (bit <- (accWidth / 2 - 1) to 0 by -1) {
      val trial = root | (U(1, (accWidth / 2) bits) |<< bit)
      root = Mux((trial * trial).resize(accWidth) <= value, trial, root)
    }
    root
  }

  val normalized = (difference * outputScale / denominator.asSInt).resize(accWidth)
  val product = (normalized * io.gamma).resize(accWidth * 2)
  val magnitude = Mux(product < 0, -product, product)
  val roundedMagnitude = (magnitude + 32) >> 6
  val rounded = Mux(product < 0, -roundedMagnitude, roundedMagnitude)
  val affine = rounded + io.beta.resize(accWidth * 2)
  val maximum = (BigInt(1) << (dataWidth - 1)) - 1
  val minimum = -(BigInt(1) << (dataWidth - 1))

  io.inputReady := state === State.load
  io.outputValid := state === State.output
  when(affine > maximum)(io.outputData := maximum)
    .elsewhen(affine < minimum)(io.outputData := minimum)
    .otherwise(io.outputData := affine.resize(dataWidth))

  switch(state) {
    is(State.load) {
      when(io.inputValid && io.inputReady) {
        memory(index) := io.inputData
        when(index === elements - 1) {
          mean := (sumNext / elements).resize(accWidth)
          sum := 0
          index := 0
          varianceSum := 0
          state := State.variance
        } otherwise {
          sum := sumNext
          index := index + 1
        }
      }
    }
    is(State.variance) {
      when(index === elements - 1) {
        val root = integerSqrt(variance)
        denominator := Mux(root === 0, U(1, (accWidth / 2) bits), root)
        varianceSum := 0
        index := 0
        state := State.output
      } otherwise {
        varianceSum := varianceNext
        index := index + 1
      }
    }
    is(State.output) {
      when(io.outputValid && io.outputReady) {
        when(index === elements - 1) {
          index := 0
          state := State.load
        } otherwise {
          index := index + 1
        }
      }
    }
  }
}
