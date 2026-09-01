package operators.matrix

import chisel3._

/** One signed scalar MAC step used by the generic MatMul scheduler.
  *
  * The scheduler supplies addresses and the reduction index. Moving arithmetic
  * behind this boundary keeps the controller independent of the eventual
  * scalar or systolic implementation selected for matrix execution.
  */
final class MatMulNode extends Module {
  val io = IO(new Bundle {
    val operandA = Input(SInt(32.W))
    val operandB = Input(SInt(32.W))
    val accumulator = Input(SInt(64.W))
    val first = Input(Bool())
    val next = Output(SInt(64.W))
  })

  val product = (io.operandA.pad(64) * io.operandB.pad(64))(63, 0).asSInt
  io.next := Mux(io.first, 0.S(64.W), io.accumulator) + product
}
