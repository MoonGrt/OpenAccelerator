package operators.matrix

import spinal.core._

/** One signed scalar MAC step used by the generic MatMul scheduler.
  *
  * The scheduler supplies addresses and the reduction index. Moving arithmetic
  * behind this boundary keeps the controller independent of the eventual
  * scalar or systolic implementation selected for matrix execution.
  */
final class MatMulNode extends Component {
  val io = new Bundle {
    val operandA = in SInt (32 bits)
    val operandB = in SInt (32 bits)
    val accumulator = in SInt (64 bits)
    val first = in Bool ()
    val next = out SInt (64 bits)
  }

  io.next := Mux(io.first, S(0, 64 bits), io.accumulator) + (io.operandA * io.operandB).resize(64)
}
