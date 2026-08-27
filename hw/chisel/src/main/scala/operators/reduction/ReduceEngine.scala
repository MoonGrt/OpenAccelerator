package operators.reduction

import chisel3._
import chisel3.util._

/** Fixed-length sum, mean, or maximum stream reduction. */
class ReduceEngine(dataWidth: Int = 8, accWidth: Int = 32, elements: Int = 4) extends Module {
  private val indexWidth = math.max(1, log2Ceil(elements))
  val io = IO(new Bundle {
    val mode = Input(UInt(2.W))
    val input_valid = Input(Bool()); val input_ready = Output(Bool());
    val input_data = Input(SInt(dataWidth.W))
    val output_valid = Output(Bool()); val output_ready = Input(Bool());
    val output_data = Output(SInt(accWidth.W))
  })
  val count = RegInit(0.U(indexWidth.W)); val full = RegInit(false.B);
  val accumulator = RegInit(0.S(accWidth.W))
  io.input_ready := !full; io.output_valid := full
  io.output_data := Mux(io.mode === 1.U, accumulator / elements.S, accumulator)
  when(full && io.output_ready) { full := false.B; count := 0.U; accumulator := 0.S }
    .elsewhen(io.input_valid && io.input_ready) {
      when(count === 0.U)(accumulator := io.input_data)
        .elsewhen(io.mode === 2.U) {
          when(io.input_data > accumulator)(accumulator := io.input_data)
        }
        .otherwise(accumulator := accumulator + io.input_data)
      when(count === (elements - 1).U)(full := true.B).otherwise(count := count + 1.U)
    }
}
