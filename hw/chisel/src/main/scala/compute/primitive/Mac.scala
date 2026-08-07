package compute.primitive

import chisel3._

/** Generic signed int8 multiply-accumulate primitive. */
class NNMac extends RawModule {
  val lhs = IO(Input(SInt(8.W)))
  val rhs = IO(Input(SInt(8.W)))
  val acc = IO(Input(SInt(32.W)))
  val result = IO(Output(SInt(32.W)))

  val product = (lhs * rhs).pad(32)
  result := (acc + product)(31, 0).asSInt
}
