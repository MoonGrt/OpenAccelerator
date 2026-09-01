package compute.primitive

import spinal.core._

/** Signed activation dot product with packed signed int4 weights. */
class Int4DotProduct(
    dataWidth: Int = 8,
    weightWidth: Int = 4,
    accWidth: Int = 32,
    elementCount: Int = 4
) extends Component {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(weightWidth == 4, "the public compact-weight format is signed int4")
  require(accWidth >= 16 && accWidth <= 64 && elementCount > 0)

  val io = new Bundle {
    val lhs = in Vec (SInt(dataWidth bits), elementCount)
    val weights = in Vec (SInt(weightWidth bits), elementCount)
    val bias = in SInt (accWidth bits)
    val result = out SInt (accWidth bits)
  }

  var sum = io.bias
  for (index <- 0 until elementCount)
    sum = (sum + io.lhs(index) * io.weights(index)).resize(accWidth)
  io.result := sum
}
