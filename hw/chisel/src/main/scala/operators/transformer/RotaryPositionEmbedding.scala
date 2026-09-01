package operators.transformer

import chisel3._

/** Pair-wise rotary position embedding for signed fixed-point tensors.
  *
  * Input/output data is signed (the network path uses int8 Q4). Cosine and
  * sine are signed Q1.14 by default. The one-entry elastic output register
  * keeps both results stable under backpressure and permits one pair per cycle.
  */
class RotaryPositionEmbedding(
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
    val inputValid = Input(Bool())
    val inputReady = Output(Bool())
    val inputEven = Input(SInt(dataWidth.W))
    val inputOdd = Input(SInt(dataWidth.W))
    val inputCos = Input(SInt(coefficientWidth.W))
    val inputSin = Input(SInt(coefficientWidth.W))
    val outputValid = Output(Bool())
    val outputReady = Input(Bool())
    val outputEven = Output(SInt(dataWidth.W))
    val outputOdd = Output(SInt(dataWidth.W))
  })

  private val core = Module(
    new RotaryNode(dataWidth, accWidth, coefficientWidth, coefficientFractionBits)
  )
  core.io.inputEven := io.inputEven
  core.io.inputOdd := io.inputOdd
  core.io.inputCos := io.inputCos
  core.io.inputSin := io.inputSin

  private val valid = RegInit(false.B)
  private val even = RegInit(0.S(dataWidth.W))
  private val odd = RegInit(0.S(dataWidth.W))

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
