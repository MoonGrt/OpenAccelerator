package operators.tensor

import chisel3._
import chisel3.util._

/** Buffered rank-1..4 row-major static axis permutation. */
class Permute(dimensions: Seq[Int], order: Seq[Int], dataWidth: Int = 8) extends Module {
  require(dimensions.nonEmpty && dimensions.length <= 4 && dimensions.forall(_ > 0))
  require(order.sorted == dimensions.indices)
  private val elements = dimensions.product
  private val outputDimensions = order.map(dimensions)
  private val inputStrides = dimensions.indices.map(i => dimensions.drop(i + 1).product)
  private val outputStrides = outputDimensions.indices.map(i => outputDimensions.drop(i + 1).product)
  val io = IO(new Bundle {
    val inputValid = Input(Bool()); val inputReady = Output(Bool())
    val inputData = Input(SInt(dataWidth.W)); val outputValid = Output(Bool())
    val outputReady = Input(Bool()); val outputData = Output(SInt(dataWidth.W))
  })
  val memory = Reg(Vec(elements, SInt(dataWidth.W)))
  val inputIndex = RegInit(0.U(math.max(1, log2Ceil(elements)).W))
  val outputIndex = RegInit(0.U(math.max(1, log2Ceil(elements)).W))
  val loaded = RegInit(false.B)
  val sourceTerms = order.indices.map { outputAxis =>
    val coordinate = (outputIndex / outputStrides(outputAxis).U) % outputDimensions(outputAxis).U
    coordinate * inputStrides(order(outputAxis)).U
  }
  val source = sourceTerms.reduce(_ + _)
  io.inputReady := !loaded; io.outputValid := loaded
  io.outputData := memory(source(math.max(1, log2Ceil(elements)) - 1, 0))
  when(io.inputValid && io.inputReady) {
    memory(inputIndex) := io.inputData
    when(inputIndex === (elements - 1).U) { inputIndex := 0.U; loaded := true.B }
      .otherwise { inputIndex := inputIndex + 1.U }
  }
  when(io.outputValid && io.outputReady) {
    when(outputIndex === (elements - 1).U) { outputIndex := 0.U; loaded := false.B }
      .otherwise { outputIndex := outputIndex + 1.U }
  }
}
