package operators.cnn

import spinal.core._

/** One combinational signed-int8 2x2 max/average pooling cell. */
class Pool2D extends Component {
  val io = new Bundle {
    val a = in SInt (8 bits)
    val b = in SInt (8 bits)
    val c = in SInt (8 bits)
    val d = in SInt (8 bits)
    val mode = in Bool ()
    val result = out SInt (8 bits)
  }

  val ab = Mux(io.a > io.b, io.a, io.b)
  val cd = Mux(io.c > io.d, io.c, io.d)
  val maximum = Mux(ab > cd, ab, cd)
  val sum = (io.a.resize(32) + io.b.resize(32) +
    io.c.resize(32) + io.d.resize(32)).resize(32)
  io.result := Mux(io.mode, (sum / 4).resize(8), maximum)
}
