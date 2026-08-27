package operators.tensor

import spinal.core._

class ElementwiseEngine(dataWidth: Int = 8, accWidth: Int = 32) extends Component {
  val io = new Bundle {
    val lhs = in SInt (dataWidth bits); val rhs = in SInt (dataWidth bits);
    val mode = in UInt (2 bits); val shift = in UInt (6 bits);
    val result = out SInt (dataWidth bits)
  }
  val product = (io.lhs * io.rhs).resize(accWidth);
  val magnitude = Mux(product < 0, -product, product);
  val offset = (S(1, accWidth bits) |<< (io.shift - 1)).resize(accWidth)
  val rounded = Mux(
    io.shift === 0,
    product,
    Mux(product < 0, -((magnitude + offset) >> io.shift), (magnitude + offset) >> io.shift)
  )
  val value = SInt(accWidth bits); value := Mux(io.lhs < io.rhs, io.lhs, io.rhs).resize(accWidth)
  switch(io.mode) {
    is(0)(value := (io.lhs + io.rhs).resize(accWidth))
    is(1)(value := rounded)
    is(2)(value := Mux(io.lhs > io.rhs, io.lhs, io.rhs).resize(accWidth))
  }
  val maximum = (BigInt(1) << (dataWidth - 1)) - 1; val minimum = -(BigInt(1) << (dataWidth - 1))
  when(value > maximum)(io.result := maximum)
    .elsewhen(value < minimum)(io.result := minimum)
    .otherwise(io.result := value.resize(dataWidth))
}
