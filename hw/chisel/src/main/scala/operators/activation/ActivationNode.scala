package operators.activation

import accel.NetworkOpcode
import chisel3._
import chisel3.util._

/** Bit-exact activation datapath used by generated network mappings.
  *
  * Unlike the standalone educational [[Activation]] component, this node follows the network
  * contract's nearest-away rounding and canonical LUT definitions.
  */
final class ActivationNode(
    geluLut: Seq[Int],
    sigmoidLut: Seq[Int],
    tanhLut: Seq[Int],
    siluLut: Seq[Int]
) extends RawModule {
  val io = IO(new Bundle {
    val opcode = Input(UInt(8.W))
    val value = Input(SInt(32.W))
    val parameter = Input(SInt(32.W))
    val result = Output(SInt(64.W))
  })

  private def table(values: Seq[Int]) = {
    require(values.size == 256)
    VecInit(values.map(_.S(8.W)))
  }
  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0.S, -value, value)
    Mux(
      value < 0.S,
      -((magnitude + divisor / 2.S) / divisor),
      (magnitude + divisor / 2.S) / divisor
    )
  }

  private val gelu = table(geluLut)
  private val sigmoid = table(sigmoidLut)
  private val tanh = table(tanhLut)
  private val silu = table(siluLut)
  private val value = io.value.pad(64)
  private val parameter = io.parameter.pad(64)
  private val lutIndex = (io.value(7, 0).asUInt + 128.U)(7, 0)
  private val transformed = WireDefault(value)

  switch(io.opcode) {
    is(NetworkOpcode.Relu.U)(transformed := Mux(io.value < 0.S, 0.S, value))
    is(NetworkOpcode.Relu6.U) {
      transformed := Mux(io.value < 0.S, 0.S, Mux(value > parameter, parameter, value))
    }
    is(NetworkOpcode.Leaky.U) {
      transformed := Mux(io.value < 0.S, roundDiv(value * parameter, 128.S), value)
    }
    is(NetworkOpcode.HardSwish.U) {
      transformed := Mux(
        io.value <= -48.S,
        0.S,
        Mux(io.value >= 48.S, value, roundDiv(value * (value + 48.S), 96.S))
      )
    }
    is(NetworkOpcode.Gelu.U)(transformed := gelu(lutIndex).pad(64))
    is(NetworkOpcode.Sigmoid.U)(transformed := sigmoid(lutIndex).pad(64))
    is(NetworkOpcode.Tanh.U)(transformed := tanh(lutIndex).pad(64))
    is(NetworkOpcode.Silu.U)(transformed := silu(lutIndex).pad(64))
  }
  io.result := transformed
}
