package operators.activation

import chisel3._
import chisel3.util._

/** Runtime-selectable signed int8 activation functions. */
class NNActivation extends RawModule {
  val value = IO(Input(SInt(8.W)))
  val mode = IO(Input(UInt(3.W)))
  val activation_param = IO(Input(UInt(8.W)))
  val result = IO(Output(SInt(8.W)))

  val extended = value.pad(16)
  val parameter = activation_param.zext.pad(16)
  val leakyProduct = (value * activation_param.zext).pad(16)
  val hardDivisor = (activation_param << 1).pad(32).asSInt
  val hardGateUnclipped = extended + parameter
  val hardGate = Mux(hardGateUnclipped < 0.S, 0.S(16.W),
    Mux(hardGateUnclipped > hardDivisor, hardDivisor(15, 0).asSInt,
      hardGateUnclipped))
  val hardProduct = (value * hardGate).pad(32)
  val activated = WireDefault(extended)

  switch(mode) {
    is(1.U) { activated := Mux(value < 0.S, 0.S, extended) }
    is(2.U) {
      activated := Mux(value < 0.S, 0.S,
        Mux(extended > parameter, parameter, extended))
    }
    is(3.U) {
      activated := Mux(value < 0.S, leakyProduct >> 7, extended)
    }
    is(4.U) {
      activated := Mux(activation_param === 0.U, 0.S,
        (hardProduct / hardDivisor)(15, 0).asSInt)
    }
    is(5.U) {
      activated := Mux(activation_param === 0.U, 0.S,
        (hardProduct / hardDivisor)(15, 0).asSInt)
    }
  }

  result := Mux(activated > 127.S, 127.S(8.W),
    Mux(activated < (-128).S, (-128).S(8.W), activated(7, 0).asSInt))
}
