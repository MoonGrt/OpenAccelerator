package compute.primitive

import spinal.core._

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
) extends Component {
  require(dataWidth >= 4 && dataWidth <= 16)
  require(accWidth >= 16 && accWidth <= 64)
  private val internalWidth = math.max(65, accWidth + multiplierWidth)

  val io = new Bundle {
    val value = in SInt (accWidth bits)
    val multiplier = in SInt (multiplierWidth bits)
    val shift = in UInt (6 bits)
    val result = out SInt (dataWidth bits)
  }

  private val product = (io.value * io.multiplier).resize(internalWidth)
  private val magnitude = Mux(product < 0, -product, product)
  private val biases = Vec((0 until 64).map { amount =>
    S(if (amount == 0) BigInt(0) else BigInt(1) << (amount - 1), internalWidth bits)
  })
  private val roundedMagnitude = ((magnitude + biases(io.shift)) >> io.shift).resize(internalWidth)
  private val scaled = Mux(io.shift === 0, product, Mux(product < 0, -roundedMagnitude, roundedMagnitude))
  private val minimum = S(-(BigInt(1) << (dataWidth - 1)), internalWidth bits)
  private val maximum = S((BigInt(1) << (dataWidth - 1)) - 1, internalWidth bits)

  io.result := Mux(
    scaled < minimum,
    minimum.resize(dataWidth),
    Mux(scaled > maximum, maximum.resize(dataWidth), scaled.resize(dataWidth))
  )
}
