package compute.primitive

import chisel3._

/** Runtime-selectable signed int8/int4 weight dot product. */
class MixedPrecisionDotProduct(dataWidth: Int = 8, accWidth: Int = 32, elements: Int = 4)
    extends RawModule {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(accWidth >= 16 && accWidth <= 64 && elements > 0)

  val lhs = IO(Input(Vec(elements, SInt(dataWidth.W))))
  val denseWeights = IO(Input(Vec(elements, SInt(dataWidth.W))))
  val compactWeights = IO(Input(Vec(elements, SInt(4.W))))
  val useInt4 = IO(Input(Bool()))
  val bias = IO(Input(SInt(accWidth.W)))
  val result = IO(Output(SInt(accWidth.W)))

  val products = lhs.indices.map { index =>
    val selected = Mux(useInt4, compactWeights(index).pad(dataWidth), denseWeights(index))
    lhs(index) * selected
  }
  result := products.foldLeft(bias)((sum, product) => (sum + product)(accWidth - 1, 0).asSInt)
}
