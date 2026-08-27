package operators.reduction

import chisel3._
import chisel3.util._

/** Lowest-index winner for a fixed-length signed stream. */
class ArgMax(dataWidth: Int = 32, elements: Int = 10, indexWidth: Int = 16) extends Module {
  private val counterWidth = math.max(1, log2Ceil(elements))
  val io = IO(new Bundle {
    val input_valid = Input(Bool()); val input_ready = Output(Bool());
    val input_data = Input(SInt(dataWidth.W))
    val output_valid = Output(Bool()); val output_ready = Input(Bool());
    val output_index = Output(UInt(indexWidth.W))
  })
  val index = RegInit(0.U(counterWidth.W)); val full = RegInit(false.B)
  val bestValue = Reg(SInt(dataWidth.W)); val bestIndex = RegInit(0.U(indexWidth.W))
  io.input_ready := !full; io.output_valid := full; io.output_index := bestIndex
  when(full && io.output_ready) { full := false.B; index := 0.U }
    .elsewhen(io.input_valid && io.input_ready) {
      when(index === 0.U || io.input_data > bestValue) {
        bestValue := io.input_data; bestIndex := index
      }
      when(index === (elements - 1).U)(full := true.B).otherwise(index := index + 1.U)
    }
}
