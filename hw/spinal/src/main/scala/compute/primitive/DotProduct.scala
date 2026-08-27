package compute.primitive

import spinal.core._

/** Parameterized signed dot product with a wrapping accumulator. */
class DotProduct(dataWidth: Int = 8, accWidth: Int = 32, elementCount: Int = 4) extends Component {
  require(dataWidth >= 4 && dataWidth <= 16 && accWidth >= 16 && accWidth <= 64 && elementCount > 0)
  val io = new Bundle {
    val lhs = in Vec (SInt(dataWidth bits), elementCount);
    val rhs = in Vec (SInt(dataWidth bits), elementCount)
    val bias = in SInt (accWidth bits); val result = out SInt (accWidth bits)
  }
  var sum = io.bias
  for (index <- 0 until elementCount) sum = (sum + io.lhs(index) * io.rhs(index)).resize(accWidth)
  io.result := sum
}
