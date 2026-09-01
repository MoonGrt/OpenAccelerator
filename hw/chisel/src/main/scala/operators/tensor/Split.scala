package operators.tensor

import chisel3._
import chisel3.util._

/** Row-major static-axis tensor split with independent ready/valid outputs. */
final class Split(
    elements: Int = 6,
    axisDimension: Int = 3,
    innerSize: Int = 1,
    splitSizes: Seq[Int] = Seq(1, 2),
    dataWidth: Int = 8
) extends Module {
  require(elements > 0 && axisDimension > 0 && innerSize > 0)
  require(splitSizes.nonEmpty && splitSizes.length <= 4 && splitSizes.forall(_ > 0))
  require(splitSizes.sum == axisDimension)

  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val inputReady = Output(Bool())
    val inputData = Input(UInt(dataWidth.W))
    val outputValid = Output(Vec(splitSizes.length, Bool()))
    val outputReady = Input(Vec(splitSizes.length, Bool()))
    val outputData = Output(Vec(splitSizes.length, UInt(dataWidth.W)))
  })

  private val inputIndex = RegInit(0.U(math.max(1, log2Ceil(elements)).W))
  private val axisCoordinate = (inputIndex / innerSize.U) % axisDimension.U
  private val selectedOutput = WireDefault(0.U(math.max(1, log2Ceil(splitSizes.length)).W))
  private var boundary = splitSizes.head
  for (port <- 1 until splitSizes.length) {
    when(axisCoordinate >= boundary.U) { selectedOutput := port.U }
    boundary += splitSizes(port)
  }
  for (port <- splitSizes.indices) {
    io.outputValid(port) := io.inputValid && selectedOutput === port.U
    io.outputData(port) := io.inputData
  }
  io.inputReady := io.outputReady(selectedOutput)
  when(io.inputValid && io.inputReady) {
    inputIndex := Mux(inputIndex === (elements - 1).U, 0.U, inputIndex + 1.U)
  }
}
