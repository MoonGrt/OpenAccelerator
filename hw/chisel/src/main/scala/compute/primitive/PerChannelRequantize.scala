package compute.primitive

import chisel3._
import chisel3.util._

/** One selected channel of signed multiplier/right-shift requantization.
  *
  * The surrounding scheduler maps an output coordinate to the corresponding
  * multiplier and shift. Arithmetic rounds ties away from zero and saturates
  * to the configured signed result width.
  */
final class PerChannelRequantize(
    dataWidth: Int = 8,
    accWidth: Int = 32,
    multiplierWidth: Int = 32
) extends RawModule {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(accWidth >= 16 && accWidth <= 64)
  private val internalWidth = math.max(65, accWidth + multiplierWidth)

  val value = IO(Input(SInt(accWidth.W)))
  val multiplier = IO(Input(SInt(multiplierWidth.W)))
  val shift = IO(Input(UInt(6.W)))
  val result = IO(Output(SInt(dataWidth.W)))

  private val product = (value * multiplier).pad(internalWidth)
  private val magnitude = Mux(product < 0.S, -product, product)
  private val biases = VecInit((0 until 64).map { amount =>
    (if (amount == 0) BigInt(0) else BigInt(1) << (amount - 1)).S(internalWidth.W)
  })
  private val roundedMagnitude = ((magnitude + biases(shift)).asSInt >> shift).asSInt
  private val scaled = Mux(shift === 0.U, product, Mux(product < 0.S, -roundedMagnitude, roundedMagnitude))
  private val minimum = (-(BigInt(1) << (dataWidth - 1))).S(internalWidth.W)
  private val maximum = ((BigInt(1) << (dataWidth - 1)) - 1).S(internalWidth.W)

  result := Mux(
    scaled < minimum,
    minimum(dataWidth - 1, 0).asSInt,
    Mux(scaled > maximum, maximum(dataWidth - 1, 0).asSInt, scaled(dataWidth - 1, 0).asSInt)
  )
}
