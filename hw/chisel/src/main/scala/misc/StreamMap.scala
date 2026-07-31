package misc

import chisel3._

class LeNet5StreamMap extends Module {
  val io = IO(new Bundle {
    val secondLayer = Input(Bool())
    val outputChannel = Input(UInt(4.W))
    val tap = Input(UInt(8.W))
    val address = Output(UInt(11.W))
  })

  io.address := Mux(io.secondLayer,
    150.U + (io.tap / 25.U) * 300.U +
      io.outputChannel * 25.U + io.tap % 25.U,
    io.outputChannel * 25.U + io.tap)
}
