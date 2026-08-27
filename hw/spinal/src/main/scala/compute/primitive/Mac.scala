package compute.primitive

import spinal.core._

/** Generic signed int8 multiply-accumulate primitive. */
class Mac extends Component {
  val io = new Bundle {
    val lhs = in SInt (8 bits)
    val rhs = in SInt (8 bits)
    val acc = in SInt (32 bits)
    val result = out SInt (32 bits)
  }
  io.result := (io.acc + (io.lhs * io.rhs).resize(32)).resize(32)
}
