package operators.tensor

import chisel3._
import chisel3.util._

/** Buffered CHW<->HWC layout conversion for a fixed tensor shape. */
class LayoutConvert(
    channels: Int = 2,
    height: Int = 2,
    width: Int = 2,
    chwToHwc: Boolean = true) extends Module {
  require(channels >= 1 && height >= 1 && width >= 1)
  private val elements = channels * height * width
  private val spatial = height * width
  private val indexWidth = math.max(1, log2Ceil(elements))
  val io = IO(new Bundle {
    val input_valid = Input(Bool())
    val input_ready = Output(Bool())
    val input_data = Input(SInt(8.W))
    val output_valid = Output(Bool())
    val output_ready = Input(Bool())
    val output_data = Output(SInt(8.W))
  })

  val outputState = RegInit(false.B)
  val inputIndex = RegInit(0.U(indexWidth.W))
  val outputIndex = RegInit(0.U(indexWidth.W))
  val memory = Reg(Vec(elements, SInt(8.W)))
  val sourceAddressWide = if (chwToHwc) {
    val channel = outputIndex % channels.U
    val spatialIndex = outputIndex / channels.U
    channel * spatial.U + spatialIndex
  } else {
    val channel = outputIndex / spatial.U
    val spatialIndex = outputIndex % spatial.U
    spatialIndex * channels.U + channel
  }
  val sourceAddress = sourceAddressWide(indexWidth - 1, 0)
  io.input_ready := !outputState
  io.output_valid := outputState
  io.output_data := memory(sourceAddress)

  when(!outputState && io.input_valid && io.input_ready) {
    memory(inputIndex) := io.input_data
    when(inputIndex === (elements - 1).U) {
      inputIndex := 0.U; outputIndex := 0.U; outputState := true.B
    }.otherwise { inputIndex := inputIndex + 1.U }
  }
  when(outputState && io.output_valid && io.output_ready) {
    when(outputIndex === (elements - 1).U) {
      outputIndex := 0.U; outputState := false.B
    }.otherwise { outputIndex := outputIndex + 1.U }
  }
}
