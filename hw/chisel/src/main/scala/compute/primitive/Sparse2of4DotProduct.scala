package compute.primitive

import chisel3._

/** Runtime-selectable dense or canonical structured 2:4 signed dot product.
  *
  * Sparse encodings contain two weights and two source indices.  Requiring the
  * indices to be strictly increasing gives every 2:4 pattern one canonical
  * representation.  Invalid sparse encodings return the bias unchanged.
  */
class Sparse2of4DotProduct(dataWidth: Int = 8, accWidth: Int = 32) extends RawModule {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(accWidth >= 16 && accWidth <= 64)

  val lhs = IO(Input(Vec(4, SInt(dataWidth.W))))
  val denseWeights = IO(Input(Vec(4, SInt(dataWidth.W))))
  val sparseWeights = IO(Input(Vec(2, SInt(dataWidth.W))))
  val sparseIndices = IO(Input(Vec(2, UInt(2.W))))
  val useSparse = IO(Input(Bool()))
  val bias = IO(Input(SInt(accWidth.W)))
  val patternValid = IO(Output(Bool()))
  val result = IO(Output(SInt(accWidth.W)))

  private def wrapAdd(sum: SInt, product: SInt): SInt =
    (sum + product)(accWidth - 1, 0).asSInt

  val denseSum = lhs.indices
    .map(index => lhs(index) * denseWeights(index))
    .foldLeft(bias)(wrapAdd)
  val sparseSum = sparseWeights.indices
    .map(index => lhs(sparseIndices(index)) * sparseWeights(index))
    .foldLeft(bias)(wrapAdd)
  val canonicalPattern = sparseIndices(0) < sparseIndices(1)

  patternValid := !useSparse || canonicalPattern
  result := Mux(useSparse, Mux(canonicalPattern, sparseSum, bias), denseSum)
}
