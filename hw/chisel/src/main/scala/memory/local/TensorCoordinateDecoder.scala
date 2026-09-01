package memory.local

import chisel3._
import chisel3.util._

/** Converts a row-major linear tensor index into rank-1 to rank-4 coordinates.
  *
  * Dimensions beyond `rank` are ignored and their coordinates remain zero.
  * Network descriptors guarantee that every active dimension is non-zero.
  */
final class TensorCoordinateDecoder extends Module {
  val io = IO(new Bundle {
    val rank = Input(UInt(3.W))
    val dimensions = Input(Vec(4, UInt(32.W)))
    val linearIndex = Input(UInt(32.W))
    val coordinates = Output(Vec(4, UInt(32.W)))
  })

  io.coordinates.foreach(_ := 0.U)
  switch(io.rank) {
    is(1.U) { io.coordinates(0) := io.linearIndex }
    is(2.U) {
      io.coordinates(0) := io.linearIndex / io.dimensions(1)
      io.coordinates(1) := io.linearIndex % io.dimensions(1)
    }
    is(3.U) {
      io.coordinates(0) := io.linearIndex / (io.dimensions(1) * io.dimensions(2))
      io.coordinates(1) := (io.linearIndex / io.dimensions(2)) % io.dimensions(1)
      io.coordinates(2) := io.linearIndex % io.dimensions(2)
    }
    is(4.U) {
      io.coordinates(0) :=
        io.linearIndex / (io.dimensions(1) * io.dimensions(2) * io.dimensions(3))
      io.coordinates(1) :=
        (io.linearIndex / (io.dimensions(2) * io.dimensions(3))) % io.dimensions(1)
      io.coordinates(2) := (io.linearIndex / io.dimensions(3)) % io.dimensions(2)
      io.coordinates(3) := io.linearIndex % io.dimensions(3)
    }
  }
}
