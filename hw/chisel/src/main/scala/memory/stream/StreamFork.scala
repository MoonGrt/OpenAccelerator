package memory.stream

import chisel3._

class StreamFork(dataWidth: Int = 8, outputs: Int = 2) extends Module {
  val io = IO(new Bundle {
    val input_valid = Input(Bool()); val input_ready = Output(Bool());
    val input_data = Input(UInt(dataWidth.W))
    val output_valid = Output(Vec(outputs, Bool())); val output_ready = Input(Vec(outputs, Bool()));
    val output_data = Output(Vec(outputs, UInt(dataWidth.W)))
  })
  val pending = RegInit(VecInit(Seq.fill(outputs)(false.B))); val data = Reg(UInt(dataWidth.W))
  io.input_ready := !pending.asUInt.orR; io.output_valid := pending;
  io.output_data := VecInit(Seq.fill(outputs)(data))
  for (i <- 0 until outputs) when(pending(i) && io.output_ready(i))(pending(i) := false.B)
  when(io.input_valid && io.input_ready) { data := io.input_data; pending.foreach(_ := true.B) }
}
