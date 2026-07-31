package operators.cnn

import chisel3._

class LeNet5MaxPool extends Module {
  val io = IO(new Bundle {
    val data = Input(Vec(4, SInt(8.W)))
    val result = Output(SInt(8.W))
  })

  io.result := io.data.reduce((a, b) => Mux(a > b, a, b))
}
