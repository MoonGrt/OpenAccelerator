package operators.activation

import spinal.core._

/** Runtime-selectable signed int8 activation functions. */
class Activation extends Component {
  val io = new Bundle {
    val value = in SInt (8 bits)
    val mode = in UInt (3 bits)
    val activationParam = in UInt (8 bits)
    val result = out SInt (8 bits)
  }

  val extended = io.value.resize(16)
  val parameter = io.activationParam.resize(9).asSInt.resize(16)
  val leakyProduct = (io.value * io.activationParam.resize(9).asSInt).resize(16)
  val hardDivisor = (io.activationParam.resize(32) |<< 1).asSInt
  val hardGateUnclipped = (extended + parameter).resize(16)
  val hardGate = SInt(16 bits)
  hardGate := Mux(
    hardGateUnclipped < 0,
    S(0, 16 bits),
    Mux(hardGateUnclipped > hardDivisor, hardDivisor.resize(16), hardGateUnclipped)
  )
  val hardProduct = (io.value * hardGate).resize(32)
  val activated = SInt(16 bits)
  activated := extended
  switch(io.mode) {
    is(1)(activated := Mux(io.value < 0, S(0, 16 bits), extended))
    is(2) {
      activated := Mux(io.value < 0, S(0, 16 bits), Mux(extended > parameter, parameter, extended))
    }
    is(3)(activated := Mux(io.value < 0, leakyProduct >> 7, extended))
    is(4) {
      activated := Mux(
        io.activationParam === 0,
        S(0, 16 bits),
        (hardProduct / hardDivisor).resize(16)
      )
    }
    is(5) {
      activated := Mux(
        io.activationParam === 0,
        S(0, 16 bits),
        (hardProduct / hardDivisor).resize(16)
      )
    }
  }
  when(activated > 127) {
    io.result := 127
  } elsewhen (activated < -128) {
    io.result := -128
  } otherwise {
    io.result := activated.resize(8)
  }
}
