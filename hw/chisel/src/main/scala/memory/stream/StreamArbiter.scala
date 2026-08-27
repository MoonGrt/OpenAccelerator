package memory.stream

import chisel3._
import chisel3.util._

class StreamArbiter(dataWidth: Int = 8, inputs: Int = 2) extends RawModule {
  val input_valid = IO(Input(Vec(inputs, Bool())));
  val input_ready = IO(Output(Vec(inputs, Bool())));
  val input_data = IO(Input(Vec(inputs, UInt(dataWidth.W))))
  val output_valid = IO(Output(Bool())); val output_ready = IO(Input(Bool()));
  val output_data = IO(Output(UInt(dataWidth.W)))
  val chosen = PriorityEncoder(input_valid); output_valid := input_valid.asUInt.orR;
  output_data := input_data(chosen)
  input_ready := VecInit((0 until inputs).map(i => output_ready && output_valid && chosen === i.U))
}
