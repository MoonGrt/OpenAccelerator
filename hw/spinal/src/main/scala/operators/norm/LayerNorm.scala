package operators.norm

import spinal.core._

/** Fixed-length integer LayerNorm without affine gamma/beta. */
class NNLayerNorm(elements: Int = 4, outputScale: Int = 32) extends Component {
  require(elements >= 1 && outputScale >= 1)
  private val indexWidth = math.max(1, log2Up(elements))
  val io = new Bundle {
    val inputValid = in Bool()
    val inputReady = out Bool()
    val inputData = in SInt(8 bits)
    val outputValid = out Bool()
    val outputReady = in Bool()
    val outputData = out SInt(8 bits)
  }

  object State extends SpinalEnum { val load, variance, output = newElement() }
  val state = Reg(State()) init(State.load)
  val memory = Vec(Reg(SInt(8 bits)), elements)
  val index = Reg(UInt(indexWidth bits)) init(0)
  val sum = Reg(SInt(32 bits)) init(0)
  val mean = Reg(SInt(32 bits)) init(0)
  val varianceSum = Reg(UInt(32 bits)) init(0)
  val denominator = Reg(UInt(16 bits)) init(1)
  val sumNext = (sum + io.inputData.resize(32)).resize(32)
  val difference = (memory(index).resize(32) - mean).resize(32)
  val square = (difference * difference).resize(32).asUInt
  val varianceNext = (varianceSum + square).resize(32)
  val varianceValue = varianceNext / elements

  def integerSqrt(value: UInt): UInt = {
    var root = U(0, 16 bits)
    for (bit <- 15 to 0 by -1) {
      val trial = root | (U(1, 16 bits) |<< bit)
      root = Mux((trial * trial).resize(32) <= value, trial, root)
    }
    root
  }

  val normalized = (difference * outputScale / denominator.asSInt).resize(32)
  io.inputReady := state === State.load
  io.outputValid := state === State.output
  when(normalized > 127) { io.outputData := 127 }
    .elsewhen(normalized < -128) { io.outputData := -128 }
    .otherwise { io.outputData := normalized.resize(8) }

  switch(state) {
    is(State.load) {
      when(io.inputValid && io.inputReady) {
        memory(index) := io.inputData
        when(index === elements - 1) {
          mean := (sumNext / elements).resize(32)
          sum := 0; index := 0; varianceSum := 0; state := State.variance
        } otherwise { sum := sumNext; index := index + 1 }
      }
    }
    is(State.variance) {
      when(index === elements - 1) {
        val root = integerSqrt(varianceValue)
        denominator := Mux(root === 0, U(1, 16 bits), root)
        varianceSum := 0; index := 0; state := State.output
      } otherwise { varianceSum := varianceNext; index := index + 1 }
    }
    is(State.output) {
      when(io.outputValid && io.outputReady) {
        when(index === elements - 1) { index := 0; state := State.load }
          .otherwise { index := index + 1 }
      }
    }
  }
}
