package operators.cnn

import chisel3._
import chisel3.util._

/** Fixed-element signed-int8 global average pooling stream. */
class NNGlobalAveragePool(elements: Int = 4) extends Module {
  require(elements >= 1)
  private val countWidth = math.max(1, log2Ceil(elements))
  val io = IO(new Bundle {
    val input_valid = Input(Bool())
    val input_ready = Output(Bool())
    val input_data = Input(SInt(8.W))
    val output_valid = Output(Bool())
    val output_ready = Input(Bool())
    val output_data = Output(SInt(8.W))
  })

  val count = RegInit(0.U(countWidth.W))
  val accumulator = RegInit(0.S(32.W))
  val outputValid = RegInit(false.B)
  val outputData = RegInit(0.S(8.W))
  val sumNext = accumulator + io.input_data.pad(32)
  io.input_ready := !outputValid
  io.output_valid := outputValid
  io.output_data := outputData

  when(outputValid && io.output_ready) { outputValid := false.B }
  when(io.input_valid && io.input_ready) {
    when(count === (elements - 1).U) {
      count := 0.U
      accumulator := 0.S
      outputData := (sumNext / elements.S)(7, 0).asSInt
      outputValid := true.B
    }.otherwise {
      count := count + 1.U
      accumulator := sumNext
    }
  }
}
