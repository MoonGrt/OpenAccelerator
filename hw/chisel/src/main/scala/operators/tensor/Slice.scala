package operators.tensor

import chisel3._
import chisel3.util._

/** Buffered rank-1..4 row-major static slice. */
class Slice(
    dimensions: Seq[Int],
    starts: Seq[Int],
    ends: Seq[Int],
    steps: Seq[Int],
    dataWidth: Int = 8
) extends Module {
  require(dimensions.nonEmpty && dimensions.length <= 4)
  require(Seq(starts, ends, steps).forall(_.length == dimensions.length))
  require(
    dimensions.indices.forall(i =>
      dimensions(i) > 0 && starts(i) >= 0 &&
        starts(i) < ends(i) && ends(i) <= dimensions(i) && steps(i) > 0
    )
  )
  private val inputElements = dimensions.product
  private val outputDimensions =
    dimensions.indices.map(i => (ends(i) - starts(i) + steps(i) - 1) / steps(i))
  private val outputElements = outputDimensions.product
  private val inputStrides = dimensions.indices.map(i => dimensions.drop(i + 1).product)
  private val outputStrides =
    outputDimensions.indices.map(i => outputDimensions.drop(i + 1).product)
  val io = IO(new Bundle {
    val inputValid = Input(Bool()); val inputReady = Output(Bool())
    val inputData = Input(SInt(dataWidth.W)); val outputValid = Output(Bool())
    val outputReady = Input(Bool()); val outputData = Output(SInt(dataWidth.W))
  })
  val memory = Reg(Vec(inputElements, SInt(dataWidth.W)))
  val inputIndex = RegInit(0.U(math.max(1, log2Ceil(inputElements)).W))
  val outputIndex = RegInit(0.U(math.max(1, log2Ceil(outputElements)).W))
  val loaded = RegInit(false.B)
  val source = dimensions.indices
    .map { axis =>
      val coordinate = (outputIndex / outputStrides(axis).U) % outputDimensions(axis).U
      (starts(axis).U + coordinate * steps(axis).U) * inputStrides(axis).U
    }
    .reduce(_ + _)
  io.inputReady := !loaded; io.outputValid := loaded
  io.outputData := memory(source(math.max(1, log2Ceil(inputElements)) - 1, 0))
  when(io.inputValid && io.inputReady) {
    memory(inputIndex) := io.inputData
    when(inputIndex === (inputElements - 1).U) { inputIndex := 0.U; loaded := true.B }
      .otherwise(inputIndex := inputIndex + 1.U)
  }
  when(io.outputValid && io.outputReady) {
    when(outputIndex === (outputElements - 1).U) { outputIndex := 0.U; loaded := false.B }
      .otherwise(outputIndex := outputIndex + 1.U)
  }
}
