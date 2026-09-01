package operators.normalization

import accel.NetworkOpcode
import spinal.core._

/** Bit-exact arithmetic shared by BatchNorm and integer LayerNorm scheduling. */
final class NormalizationNode extends Component {
  val io = new Bundle {
    val opcode = in UInt (8 bits)
    val sample = in SInt (32 bits)
    val accumulator = in SInt (64 bits)
    val mean = in SInt (64 bits)
    val denominator = in UInt (32 bits)
    val multiplier = in SInt (32 bits)
    val bias = in SInt (32 bits)
    val shift = in UInt (6 bits)
    val gamma = in SInt (32 bits)
    val beta = in SInt (32 bits)
    val sumNext = out SInt (64 bits)
    val varianceNext = out SInt (64 bits)
    val result = out SInt (64 bits)
  }

  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0, -value, value).resize(64)
    Mux(value < 0, -((magnitude + divisor / 2) / divisor), (magnitude + divisor / 2) / divisor)
      .resize(64)
  }
  private val sample = io.sample.resize(64)
  private val difference = sample - io.mean
  private val normalized = (difference * 16 / io.denominator.asSInt).resize(64)
  private val affine = roundDiv((normalized * io.gamma).resize(64), S(64, 64 bits)) + io.beta
  private val rmsAffine = roundDiv((normalized * io.gamma).resize(64), S(64, 64 bits))
  private val batch = roundDiv(
    (sample * io.multiplier + io.bias).resize(64),
    (U(1, 64 bits) << io.shift).asSInt
  )

  io.sumNext := (io.accumulator + sample).resize(64)
  io.varianceNext := (io.accumulator + difference * difference).resize(64)
  io.result := Mux(
    io.opcode === NetworkOpcode.BatchNorm,
    batch,
    Mux(
      io.opcode === NetworkOpcode.AffineLayerNorm,
      affine,
      Mux(io.opcode === NetworkOpcode.RMSNorm, rmsAffine, normalized)
    )
  )
}
