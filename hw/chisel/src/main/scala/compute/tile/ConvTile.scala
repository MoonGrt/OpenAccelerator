package compute.tile

import chisel3._

class LeNet5Convolution extends Module {
  val io = IO(new Bundle {
    val acc = Input(SInt(32.W))
    val lhs = Input(SInt(8.W))
    val rhs = Input(SInt(8.W))
    val next = Output(SInt(32.W))
  })

  io.next := io.acc + (io.lhs * io.rhs)
}
