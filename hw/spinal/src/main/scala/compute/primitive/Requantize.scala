package compute.primitive

import spinal.core._

/** Power-of-two requantization with selectable signed/unsigned saturation. */
class Requantize extends Component {
  val io = new Bundle {
    val value = in SInt (32 bits)
    val shift = in UInt (6 bits)
    val roundNearest = in Bool ()
    val unsignedOutput = in Bool ()
    val result = out Bits (8 bits)
  }

  val extended = io.value.resize(64)
  val magnitude = SInt(64 bits)
  magnitude := Mux(extended < 0, -extended, extended)
  val roundingBiases = Vec((0 until 64).map { amount =>
    S(if (amount == 0) BigInt(0) else BigInt(1) << (amount - 1), 64 bits)
  })
  val roundedMagnitude = ((magnitude + roundingBiases(io.shift)).resize(64) >> io.shift).resize(64)
  val rounded = SInt(64 bits)
  rounded := Mux(extended < 0, -roundedMagnitude, roundedMagnitude)
  val scaled = SInt(64 bits)
  scaled := Mux(io.shift === 0, extended, Mux(io.roundNearest, rounded, extended >> io.shift))

  val signedResult = Bits(8 bits)
  when(scaled < -128) {
    signedResult := B(0x80, 8 bits)
  } elsewhen (scaled > 127) {
    signedResult := B(0x7f, 8 bits)
  } otherwise {
    signedResult := scaled.asBits.resize(8)
  }
  val unsignedResult = Bits(8 bits)
  when(scaled < 0) {
    unsignedResult := B(0, 8 bits)
  } elsewhen (scaled > 255) {
    unsignedResult := B(0xff, 8 bits)
  } otherwise {
    unsignedResult := scaled.asBits.resize(8)
  }
  io.result := Mux(io.unsignedOutput, unsignedResult, signedResult)
}
