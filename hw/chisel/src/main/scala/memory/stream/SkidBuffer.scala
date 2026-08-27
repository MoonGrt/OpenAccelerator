package memory.stream

import chisel3._

class SkidBuffer(dataWidth: Int = 8) extends Module {
  val io = IO(new Bundle {
    val input_valid = Input(Bool()); val input_ready = Output(Bool());
    val input_data = Input(UInt(dataWidth.W))
    val output_valid = Output(Bool()); val output_ready = Input(Bool());
    val output_data = Output(UInt(dataWidth.W))
  })
  val full = RegInit(false.B); val data = Reg(UInt(dataWidth.W));
  io.input_ready := !full || io.output_ready; io.output_valid := full; io.output_data := data
  when(io.input_ready) { full := io.input_valid; when(io.input_valid)(data := io.input_data) }
}
