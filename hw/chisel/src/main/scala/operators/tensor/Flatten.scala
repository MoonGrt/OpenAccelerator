package operators.tensor

import chisel3._

/** Flatten is a shape-only operation; payload and backpressure pass through. */
class NNFlatten extends RawModule {
  val input_valid = IO(Input(Bool()))
  val input_ready = IO(Output(Bool()))
  val input_data = IO(Input(SInt(8.W)))
  val output_valid = IO(Output(Bool()))
  val output_ready = IO(Input(Bool()))
  val output_data = IO(Output(SInt(8.W)))
  input_ready := output_ready
  output_valid := input_valid
  output_data := input_data
}
