package operators.tensor

import chisel3._
import chisel3.util._

/** Buffered CHW nearest-neighbour upsampling by static integer scale factors. */
class ResizeNearest2D(
    channels: Int = 1,
    inputHeight: Int = 2,
    inputWidth: Int = 2,
    scaleHeight: Int = 2,
    scaleWidth: Int = 2,
    dataWidth: Int = 8
) extends Module {
  require(Seq(channels, inputHeight, inputWidth, scaleHeight, scaleWidth).forall(_ > 0))
  private val inputElements = channels * inputHeight * inputWidth
  private val outputHeight = inputHeight * scaleHeight
  private val outputWidth = inputWidth * scaleWidth
  private val outputElements = channels * outputHeight * outputWidth
  val io = IO(new Bundle {
    val inputValid = Input(Bool()); val inputReady = Output(Bool())
    val inputData = Input(SInt(dataWidth.W)); val outputValid = Output(Bool())
    val outputReady = Input(Bool()); val outputData = Output(SInt(dataWidth.W))
  })
  val memory = Reg(Vec(inputElements, SInt(dataWidth.W)))
  val inputIndex = RegInit(0.U(math.max(1, log2Ceil(inputElements)).W))
  val outputIndex = RegInit(0.U(math.max(1, log2Ceil(outputElements)).W))
  val loaded = RegInit(false.B)
  val row = (outputIndex / outputWidth.U) % outputHeight.U
  val column = outputIndex % outputWidth.U
  val channel = outputIndex / (outputHeight * outputWidth).U
  val source = channel * (inputHeight * inputWidth).U +
    (row / scaleHeight.U) * inputWidth.U + column / scaleWidth.U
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
