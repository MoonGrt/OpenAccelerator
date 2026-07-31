package operators.cnn

import chisel3._

class LeNet5FullConnect extends Module {
  val io = IO(new Bundle {
    val acc = Input(SInt(32.W))
    val value = Input(SInt(8.W))
    val weight = Input(SInt(8.W))
    val next = Output(SInt(32.W))
  })

  io.next := io.acc + (io.value * io.weight)
}
