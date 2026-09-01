package operators.normalization

import accel.NetworkOpcode
import chisel3._
import chisel3.util._

/** Bit-exact arithmetic shared by BatchNorm and integer LayerNorm scheduling. */
final class NormalizationNode extends RawModule {
  val io = IO(new Bundle {
    val opcode = Input(UInt(8.W))
    val sample = Input(SInt(32.W))
    val accumulator = Input(SInt(64.W))
    val mean = Input(SInt(64.W))
    val denominator = Input(UInt(32.W))
    val multiplier = Input(SInt(32.W))
    val bias = Input(SInt(32.W))
    val shift = Input(UInt(6.W))
    val gamma = Input(SInt(32.W))
    val beta = Input(SInt(32.W))
    val sumNext = Output(SInt(64.W))
    val varianceNext = Output(SInt(64.W))
    val result = Output(SInt(64.W))
  })

  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0.S, -value, value)
    Mux(value < 0.S, -((magnitude + divisor / 2.S) / divisor), (magnitude + divisor / 2.S) / divisor)
  }
  private val sample = io.sample.pad(64)
  private val difference = sample - io.mean
  private val normalized = difference * 16.S / io.denominator.zext
  private val affine = roundDiv(normalized * io.gamma.pad(64), 64.S) + io.beta.pad(64)
  private val rmsAffine = roundDiv(normalized * io.gamma.pad(64), 64.S)
  private val batch = roundDiv(
    sample * io.multiplier.pad(64) + io.bias.pad(64),
    (1.S(64.W) << io.shift).asSInt
  )

  io.sumNext := io.accumulator + sample
  io.varianceNext := io.accumulator + (difference * difference)(63, 0).asSInt
  io.result := Mux(
    io.opcode === NetworkOpcode.BatchNorm.U,
    batch,
    Mux(
      io.opcode === NetworkOpcode.AffineLayerNorm.U,
      affine,
      Mux(io.opcode === NetworkOpcode.RMSNorm.U, rmsAffine, normalized)
    )
  )
}
