package memory.local

import spinal.core._

/** Converts a row-major linear tensor index into rank-1 to rank-4 coordinates.
  *
  * Dimensions beyond `rank` are ignored and their coordinates remain zero.
  * Network descriptors guarantee that every active dimension is non-zero.
  */
final class TensorCoordinateDecoder extends Component {
  val io = new Bundle {
    val rank = in UInt (3 bits)
    val dimensions = in Vec (UInt(32 bits), 4)
    val linearIndex = in UInt (32 bits)
    val coordinates = out Vec (UInt(32 bits), 4)
  }

  io.coordinates.foreach(_ := 0)
  switch(io.rank) {
    is(U(1)) { io.coordinates(0) := io.linearIndex }
    is(U(2)) {
      io.coordinates(0) := io.linearIndex / io.dimensions(1)
      io.coordinates(1) := io.linearIndex % io.dimensions(1)
    }
    is(U(3)) {
      io.coordinates(0) := io.linearIndex / (io.dimensions(1) * io.dimensions(2))
      io.coordinates(1) := (io.linearIndex / io.dimensions(2)) % io.dimensions(1)
      io.coordinates(2) := io.linearIndex % io.dimensions(2)
    }
    is(U(4)) {
      io.coordinates(0) :=
        io.linearIndex / (io.dimensions(1) * io.dimensions(2) * io.dimensions(3))
      io.coordinates(1) :=
        (io.linearIndex / (io.dimensions(2) * io.dimensions(3))) % io.dimensions(1)
      io.coordinates(2) := (io.linearIndex / io.dimensions(3)) % io.dimensions(2)
      io.coordinates(3) := io.linearIndex % io.dimensions(3)
    }
  }
}
