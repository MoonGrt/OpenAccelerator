package compute.primitive

import chisel3._

/** Parameterized signed dot product with a wrapping accumulator. */
class DotProduct(dataWidth: Int = 8, accWidth: Int = 32, elements: Int = 4) extends RawModule {
  require(dataWidth >= 4 && dataWidth <= 16 && accWidth >= 16 && accWidth <= 64 && elements > 0)
  val lhs = IO(Input(Vec(elements, SInt(dataWidth.W))))
  val rhs = IO(Input(Vec(elements, SInt(dataWidth.W))))
  val bias = IO(Input(SInt(accWidth.W)))
  val result = IO(Output(SInt(accWidth.W)))
  result := lhs
    .zip(rhs)
    .foldLeft(bias)((sum, pair) => (sum + pair._1 * pair._2)(accWidth - 1, 0).asSInt)
}
