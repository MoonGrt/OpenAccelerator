package operators.cnn

import chisel3._

/** Fully connected dot product for one output neuron. */
class NNFullyConnected(inputs: Int = 4) extends RawModule {
  val input_data = IO(Input(UInt((inputs * 8).W)))
  val weight_data = IO(Input(UInt((inputs * 8).W)))
  val bias = IO(Input(SInt(32.W)))
  val result = IO(Output(SInt(32.W)))
  val dot = Module(new NNConvDot(inputs))
  dot.input_data := input_data; dot.weight_data := weight_data; dot.bias := bias
  result := dot.result
}
