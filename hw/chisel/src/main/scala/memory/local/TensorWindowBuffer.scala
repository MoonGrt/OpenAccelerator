package memory.local

import chisel3._
import chisel3.util._

/** Buffered row-major image-to-window adapter with ready/valid backpressure. */
class NNTensorWindowBuffer(
    imageWidth: Int = 5,
    imageHeight: Int = 4,
    kernelSize: Int = 3,
    stride: Int = 1) extends Module {
  require(imageWidth >= kernelSize && imageHeight >= kernelSize)
  require(kernelSize >= 1 && stride >= 1)

  private val pixels = imageWidth * imageHeight
  private val inputCountWidth = math.max(1, log2Ceil(pixels))
  private val rowWidth = math.max(1, log2Ceil(imageHeight))
  private val colWidth = math.max(1, log2Ceil(imageWidth))
  private val lastRow = imageHeight - kernelSize
  private val lastCol = imageWidth - kernelSize

  val io = IO(new Bundle {
    val input_valid = Input(Bool())
    val input_ready = Output(Bool())
    val input_data = Input(SInt(8.W))
    val output_valid = Output(Bool())
    val output_ready = Input(Bool())
    val output_window = Output(UInt((kernelSize * kernelSize * 8).W))
  })

  val outputState = RegInit(false.B)
  val pixelMemory = Reg(Vec(pixels, SInt(8.W)))
  val inputCount = RegInit(0.U(inputCountWidth.W))
  val outputRow = RegInit(0.U(rowWidth.W))
  val outputCol = RegInit(0.U(colWidth.W))

  io.input_ready := !outputState
  io.output_valid := outputState
  val window = for {
    row <- 0 until kernelSize
    col <- 0 until kernelSize
  } yield pixelMemory((outputRow + row.U) * imageWidth.U + outputCol + col.U)
  io.output_window := Cat(window.reverse)

  when(!outputState && io.input_valid && io.input_ready) {
    pixelMemory(inputCount) := io.input_data
    when(inputCount === (pixels - 1).U) {
      inputCount := 0.U
      outputRow := 0.U
      outputCol := 0.U
      outputState := true.B
    }.otherwise {
      inputCount := inputCount + 1.U
    }
  }

  when(outputState && io.output_valid && io.output_ready) {
    when(outputCol + stride.U > lastCol.U) {
      outputCol := 0.U
      when(outputRow + stride.U > lastRow.U) {
        outputRow := 0.U
        outputState := false.B
      }.otherwise {
        outputRow := outputRow + stride.U
      }
    }.otherwise {
      outputCol := outputCol + stride.U
    }
  }
}
