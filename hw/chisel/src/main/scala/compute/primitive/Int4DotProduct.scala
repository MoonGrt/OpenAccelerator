package compute.primitive

import chisel3._

/** Signed activation dot product with packed signed int4 weights. */
class Int4DotProduct(
    dataWidth: Int = 8,
    weightWidth: Int = 4,
    accWidth: Int = 32,
    elements: Int = 4
) extends RawModule {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(weightWidth == 4, "the public compact-weight format is signed int4")
  require(accWidth >= 16 && accWidth <= 64 && elements > 0)

  val lhs = IO(Input(Vec(elements, SInt(dataWidth.W))))
  val weights = IO(Input(Vec(elements, SInt(weightWidth.W))))
  val bias = IO(Input(SInt(accWidth.W)))
  val result = IO(Output(SInt(accWidth.W)))

  result := lhs
    .zip(weights)
    .foldLeft(bias)((sum, pair) => (sum + pair._1 * pair._2)(accWidth - 1, 0).asSInt)
}
