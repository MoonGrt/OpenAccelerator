package operators.tensor

import chisel3._
import chisel3.util._

/** Saturating add/multiply/max/min primitive with explicit multiply shift. */
class ElementwiseEngine(dataWidth: Int = 8, accWidth: Int = 32) extends RawModule {
  val lhs = IO(Input(SInt(dataWidth.W))); val rhs = IO(Input(SInt(dataWidth.W)))
  val mode = IO(Input(UInt(2.W))); val shift = IO(Input(UInt(6.W)));
  val result = IO(Output(SInt(dataWidth.W)))
  val product = (lhs * rhs).pad(accWidth); val magnitude = Mux(product < 0.S, -product, product)
  val rounded = Mux(
    shift === 0.U,
    product,
    Mux(
      product < 0.S,
      -((magnitude + (1.S(accWidth.W) << (shift - 1.U))) >> shift),
      (magnitude + (1.S(accWidth.W) << (shift - 1.U))) >> shift
    )
  )
  val minimumValue = Mux(lhs < rhs, lhs, rhs).pad(accWidth)
  val maximumValue = Mux(lhs > rhs, lhs, rhs).pad(accWidth)
  val value = MuxLookup(mode, minimumValue)(
    Seq(0.U -> (lhs +& rhs).pad(accWidth), 1.U -> rounded, 2.U -> maximumValue)
  )
  val maximum = ((BigInt(1) << (dataWidth - 1)) - 1).S;
  val minimum = -(BigInt(1) << (dataWidth - 1)).S
  result := Mux(
    value > maximum,
    maximum(dataWidth - 1, 0).asSInt,
    Mux(value < minimum, minimum(dataWidth - 1, 0).asSInt, value(dataWidth - 1, 0).asSInt)
  )
}
