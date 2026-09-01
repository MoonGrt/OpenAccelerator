package operators.tensor

import accel.NetworkOpcode
import chisel3._
import chisel3.util._

/** Bit-exact elementwise datapath for statically mapped tensor nodes.
  *
  * Layout operators such as Pad, Slice, Resize, and Concat arrive with their source address already
  * resolved, so their data operation is an identity. Multiply and explicit Requantize use the
  * network contract's nearest-away rounding priority.
  */
final class TensorNode extends RawModule {
  val io = IO(new Bundle {
    val opcode = Input(UInt(8.W))
    val input0 = Input(SInt(32.W))
    val input1 = Input(SInt(32.W))
    val multiplier = Input(SInt(32.W))
    val rightShift = Input(UInt(6.W))
    val divisor = Input(SInt(32.W))
    val shift = Input(UInt(6.W))
    val hasShift = Input(Bool())
    val result = Output(SInt(64.W))
  })

  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0.S, -value, value)
    Mux(value < 0.S, -((magnitude + divisor / 2.S) / divisor), (magnitude + divisor / 2.S) / divisor)
  }
  private def requant(value: SInt): SInt = {
    val shifted = roundDiv(value, (1.S(64.W) << io.shift).asSInt)
    val multiplied = roundDiv(
      value * io.multiplier.pad(64),
      (1.S(64.W) << io.rightShift).asSInt
    )
    val divided = roundDiv(value, io.divisor.pad(64))
    Mux(io.hasShift, shifted, Mux(io.multiplier > 0.S, multiplied, Mux(io.divisor > 0.S, divided, value)))
  }

  private val lhs = io.input0.pad(64)
  private val rhs = io.input1.pad(64)
  private val transformed = WireDefault(lhs)
  switch(io.opcode) {
    is(NetworkOpcode.Add.U)(transformed := lhs + rhs)
    is(NetworkOpcode.Multiply.U)(transformed := requant((lhs * rhs)(63, 0).asSInt))
    is(NetworkOpcode.Maximum.U)(transformed := Mux(io.input0 > io.input1, lhs, rhs))
    is(NetworkOpcode.Minimum.U)(transformed := Mux(io.input0 < io.input1, lhs, rhs))
    is(NetworkOpcode.Requantize.U)(transformed := requant(lhs))
  }
  io.result := transformed
}
