package operators.cnn

import chisel3._

/** One bit-exact multiply-accumulate step for a mapped Linear operator.
  *
  * Address generation, tensor traversal, and requantization stay in the network scheduler. The
  * node owns the arithmetic boundary so structural mappings can elaborate one datapath per Linear
  * graph node, while shared mappings elaborate one datapath for the whole operator family.
  */
final class LinearNode(weightWidth: Int = 8, activationWidth: Int = 8) extends RawModule {
  require(weightWidth == 4 || weightWidth == 8, "weight width must be 4 or 8")
  require(activationWidth >= 1 && activationWidth <= 32, "activation width must be 1 to 32")
  val io = IO(new Bundle {
    val activation = Input(SInt(32.W))
    val weight = Input(SInt(32.W))
    val bias = Input(SInt(32.W))
    val accumulator = Input(SInt(64.W))
    val first = Input(Bool())
    val next = Output(SInt(64.W))
  })

  private val initial = Mux(io.first, io.bias.pad(64), io.accumulator)
  private val activationNarrow = io.activation(activationWidth - 1, 0).asSInt
  private val weightNarrow = io.weight(weightWidth - 1, 0).asSInt
  activationNarrow.suggestName("activation_narrow")
  weightNarrow.suggestName("weight_narrow")
  io.next := initial + (activationNarrow * weightNarrow).pad(64)
}
