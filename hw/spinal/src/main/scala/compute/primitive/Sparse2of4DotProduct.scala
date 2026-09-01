package compute.primitive

import spinal.core._

/** Runtime-selectable dense or canonical structured 2:4 signed dot product.
  *
  * Sparse encodings contain two weights and two source indices. Requiring the
  * indices to be strictly increasing gives every 2:4 pattern one canonical
  * representation. Invalid sparse encodings return the bias unchanged.
  */
class Sparse2of4DotProduct(dataWidth: Int = 8, accWidth: Int = 32) extends Component {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(accWidth >= 16 && accWidth <= 64)

  val io = new Bundle {
    val lhs = in Vec (SInt(dataWidth bits), 4)
    val denseWeights = in Vec (SInt(dataWidth bits), 4)
    val sparseWeights = in Vec (SInt(dataWidth bits), 2)
    val sparseIndices = in Vec (UInt(2 bits), 2)
    val useSparse = in Bool ()
    val bias = in SInt (accWidth bits)
    val patternValid = out Bool ()
    val result = out SInt (accWidth bits)
  }

  var denseSum = io.bias
  for (index <- 0 until 4)
    denseSum = (denseSum + io.lhs(index) * io.denseWeights(index)).resize(accWidth)

  var sparseSum = io.bias
  for (index <- 0 until 2)
    sparseSum = (sparseSum + io.lhs(io.sparseIndices(index)) * io.sparseWeights(index))
      .resize(accWidth)

  val canonicalPattern = io.sparseIndices(0) < io.sparseIndices(1)
  io.patternValid := !io.useSparse || canonicalPattern
  io.result := Mux(io.useSparse, Mux(canonicalPattern, sparseSum, io.bias), denseSum)
}
