package compute.primitive

import chisel3._

class LeNet5ReLU extends Module {
  val io = IO(new Bundle {
    val value = Input(SInt(32.W))
    val result = Output(SInt(8.W))
  })

  io.result := Mux(io.value > 0.S, (io.value >> 10).asSInt, 0.S)
}
