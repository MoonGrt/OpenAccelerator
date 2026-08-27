package operators.tensor

import chisel3._
import chisel3.util._

/** Buffered CHW stream wrapper for static two-dimensional padding. */
class Pad2D(
    channels: Int = 1,
    inputHeight: Int = 2,
    inputWidth: Int = 2,
    padding: Seq[Int] = Seq(0, 0, 0, 0),
    padValue: Int = 0,
    dataWidth: Int = 8
) extends Module {
  require(Seq(channels, inputHeight, inputWidth).forall(_ > 0) && padding.length == 4)
  require(padding.forall(_ >= 0))
  private val Seq(top, bottom, left, right) = padding
  private val inputElements = channels * inputHeight * inputWidth
  private val outputHeight = inputHeight + top + bottom
  private val outputWidth = inputWidth + left + right
  private val outputElements = channels * outputHeight * outputWidth
  private val inputIndexWidth = math.max(1, log2Ceil(inputElements))
  private val outputIndexWidth = math.max(1, log2Ceil(outputElements))
  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val inputReady = Output(Bool())
    val inputData = Input(SInt(dataWidth.W))
    val outputValid = Output(Bool())
    val outputReady = Input(Bool())
    val outputData = Output(SInt(dataWidth.W))
  })
  val memory = Reg(Vec(inputElements, SInt(dataWidth.W)))
  val inputIndex = RegInit(0.U(inputIndexWidth.W))
  val outputIndex = RegInit(0.U(outputIndexWidth.W))
  val loaded = RegInit(false.B)
  val row = (outputIndex / outputWidth.U) % outputHeight.U
  val column = outputIndex % outputWidth.U
  val channel = outputIndex / (outputHeight * outputWidth).U
  val inside = row >= top.U && row < (top + inputHeight).U &&
    column >= left.U && column < (left + inputWidth).U
  val source = channel * (inputHeight * inputWidth).U +
    (row - top.U) * inputWidth.U + column - left.U
  io.inputReady := !loaded
  io.outputValid := loaded
  io.outputData := Mux(inside, memory(source(inputIndexWidth - 1, 0)), padValue.S(dataWidth.W))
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
