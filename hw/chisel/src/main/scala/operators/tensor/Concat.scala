package operators.tensor

import chisel3._
import chisel3.util._

/** Concatenate fixed-length A and B streams without storing their payloads. */
class NNConcat(aElements: Int = 2, bElements: Int = 3) extends Module {
  require(aElements >= 1 && bElements >= 1)
  private val countWidth = math.max(1, log2Ceil(math.max(aElements, bElements)))
  val io = IO(new Bundle {
    val a_valid = Input(Bool())
    val a_ready = Output(Bool())
    val a_data = Input(SInt(8.W))
    val b_valid = Input(Bool())
    val b_ready = Output(Bool())
    val b_data = Input(SInt(8.W))
    val output_valid = Output(Bool())
    val output_ready = Input(Bool())
    val output_data = Output(SInt(8.W))
  })

  val selectB = RegInit(false.B)
  val count = RegInit(0.U(countWidth.W))
  io.a_ready := !selectB && io.output_ready
  io.b_ready := selectB && io.output_ready
  io.output_valid := Mux(selectB, io.b_valid, io.a_valid)
  io.output_data := Mux(selectB, io.b_data, io.a_data)

  when(io.output_valid && io.output_ready) {
    when(!selectB) {
      when(count === (aElements - 1).U) { selectB := true.B; count := 0.U }
        .otherwise { count := count + 1.U }
    }.otherwise {
      when(count === (bElements - 1).U) { selectB := false.B; count := 0.U }
        .otherwise { count := count + 1.U }
    }
  }
}
