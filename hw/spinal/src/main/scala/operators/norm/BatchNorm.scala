package operators.norm

import spinal.core._

/** Inference BatchNorm lowered to integer affine multiply/add/shift. */
class BatchNorm(dataWidth: Int = 8, accWidth: Int = 32) extends Component {
  val io = new Bundle {
    val value = in SInt (dataWidth bits); val multiplier = in SInt (accWidth bits);
    val bias = in SInt (accWidth bits)
    val shift = in UInt (6 bits); val result = out SInt (dataWidth bits)
  }
  val wide = accWidth * 2; val scaled = (io.value * io.multiplier + io.bias).resize(wide)
  val magnitude = Mux(scaled < 0, -scaled, scaled);
  val offset = (S(1, wide bits) |<< (io.shift - 1)).resize(wide)
  val roundedMagnitude = Mux(io.shift === 0, magnitude, (magnitude + offset) >> io.shift)
  val rounded = Mux(scaled < 0, -roundedMagnitude, roundedMagnitude)
  val maximum = (BigInt(1) << (dataWidth - 1)) - 1; val minimum = -(BigInt(1) << (dataWidth - 1))
  when(rounded > maximum)(io.result := maximum)
    .elsewhen(rounded < minimum)(io.result := minimum)
    .otherwise(io.result := rounded.resize(dataWidth))
}
