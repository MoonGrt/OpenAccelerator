package compute.primitive

import spinal.core._

/** Runtime-selectable signed int8/int4 weight dot product. */
class MixedPrecisionDotProduct(dataWidth: Int = 8, accWidth: Int = 32, elementCount: Int = 4)
    extends Component {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(accWidth >= 16 && accWidth <= 64 && elementCount > 0)

  val io = new Bundle {
    val lhs = in Vec (SInt(dataWidth bits), elementCount)
    val denseWeights = in Vec (SInt(dataWidth bits), elementCount)
    val compactWeights = in Vec (SInt(4 bits), elementCount)
    val useInt4 = in Bool ()
    val bias = in SInt (accWidth bits)
    val result = out SInt (accWidth bits)
  }

  var sum = io.bias
  for (index <- 0 until elementCount) {
    val selected = Mux(io.useInt4, io.compactWeights(index).resize(dataWidth), io.denseWeights(index))
    sum = (sum + io.lhs(index) * selected).resize(accWidth)
  }
  io.result := sum
}
