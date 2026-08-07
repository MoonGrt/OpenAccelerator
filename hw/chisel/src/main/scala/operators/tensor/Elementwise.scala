package operators.tensor

import chisel3._
import chisel3.util._

/** Generic signed-int8 elementwise arithmetic with an int32 result. */
class NNElementwise extends RawModule {
  val lhs = IO(Input(SInt(8.W)))
  val rhs = IO(Input(SInt(8.W)))
  val mode = IO(Input(UInt(2.W)))
  val result = IO(Output(SInt(32.W)))

  val selected = WireDefault(lhs.pad(32) + rhs.pad(32))
  switch(mode) {
    is(1.U) { selected := (lhs * rhs).pad(32) }
    is(2.U) { selected := Mux(lhs >= rhs, lhs.pad(32), rhs.pad(32)) }
    is(3.U) { selected := Mux(lhs <= rhs, lhs.pad(32), rhs.pad(32)) }
  }
  result := selected
}
