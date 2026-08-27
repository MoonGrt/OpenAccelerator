package operators.norm

import chisel3._

/** Inference BatchNorm lowered to integer affine multiply/add/shift. */
class BatchNorm(dataWidth: Int = 8, accWidth: Int = 32) extends RawModule {
  val value = IO(Input(SInt(dataWidth.W)))
  val multiplier = IO(Input(SInt(accWidth.W)))
  val bias = IO(Input(SInt(accWidth.W)))
  val shift = IO(Input(UInt(6.W)))
  val result = IO(Output(SInt(dataWidth.W)))
  private val wide = 2 * accWidth
  val scaled = (value * multiplier + bias).pad(wide)
  val magnitude = Mux(scaled < 0.S, -scaled, scaled)
  val roundedMagnitude =
    Mux(shift === 0.U, magnitude, (magnitude + (1.S(wide.W) << (shift - 1.U))) >> shift)
  val rounded = Mux(scaled < 0.S, -roundedMagnitude, roundedMagnitude)
  val maximum = ((BigInt(1) << (dataWidth - 1)) - 1).S
  val minimum = -(BigInt(1) << (dataWidth - 1)).S
  result := Mux(
    rounded > maximum,
    maximum(dataWidth - 1, 0).asSInt,
    Mux(rounded < minimum, minimum(dataWidth - 1, 0).asSInt, rounded(dataWidth - 1, 0).asSInt)
  )
}
