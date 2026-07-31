package memory.local

import chisel3._

class LeNet5WindowBuffer extends Module {
  val io = IO(new Bundle {
    val secondLayer = Input(Bool())
    val row = Input(UInt(5.W))
    val col = Input(UInt(5.W))
    val tap = Input(UInt(8.W))
    val address = Output(UInt(13.W))
  })

  io.address := Mux(io.secondLayer,
    (io.tap / 25.U) * 144.U +
      (io.row + (io.tap % 25.U) / 5.U) * 12.U +
      io.col + (io.tap % 25.U) % 5.U,
    (io.row + io.tap / 5.U) * 28.U + io.col + io.tap % 5.U)
}
