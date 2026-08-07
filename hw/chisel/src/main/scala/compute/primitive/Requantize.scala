package compute.primitive

import chisel3._
import chisel3.util._

/** Power-of-two requantization with selectable signed/unsigned saturation. */
class NNRequantize extends RawModule {
  val value = IO(Input(SInt(32.W)))
  val shift = IO(Input(UInt(6.W)))
  val round_nearest = IO(Input(Bool()))
  val unsigned_output = IO(Input(Bool()))
  val result = IO(Output(UInt(8.W)))

  val extended = value.pad(64)
  val magnitude = Mux(extended < 0.S, -extended, extended)
  val roundingBias = VecInit((0 until 64).map { amount =>
    (if (amount == 0) BigInt(0) else BigInt(1) << (amount - 1)).S(64.W)
  })(shift)
  val roundedMagnitude = ((magnitude + roundingBias).asSInt >> shift).asSInt
  val rounded = Mux(extended < 0.S, -roundedMagnitude, roundedMagnitude)
  val scaled = Mux(shift === 0.U, extended,
    Mux(round_nearest, rounded, extended >> shift))

  val signedResult = Mux(scaled < (-128).S, "h80".U(8.W),
    Mux(scaled > 127.S, "h7f".U(8.W), scaled.asUInt(7, 0)))
  val unsignedResult = Mux(scaled < 0.S, 0.U(8.W),
    Mux(scaled > 255.S, "hff".U(8.W), scaled.asUInt(7, 0)))
  result := Mux(unsigned_output, unsignedResult, signedResult)
}
