package operators.tensor

import spinal.core._

/** Generic signed-int8 elementwise arithmetic with an int32 result. */
class NNElementwise extends Component {
  val io = new Bundle {
    val lhs = in SInt(8 bits)
    val rhs = in SInt(8 bits)
    val mode = in UInt(2 bits)
    val result = out SInt(32 bits)
  }

  io.result := (io.lhs.resize(32) + io.rhs.resize(32)).resize(32)
  switch(io.mode) {
    is(1) { io.result := (io.lhs * io.rhs).resize(32) }
    is(2) { io.result := Mux(io.lhs >= io.rhs, io.lhs.resize(32), io.rhs.resize(32)) }
    is(3) { io.result := Mux(io.lhs <= io.rhs, io.lhs.resize(32), io.rhs.resize(32)) }
  }
}
