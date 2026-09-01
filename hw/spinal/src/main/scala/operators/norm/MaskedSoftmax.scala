package operators.norm

import spinal.core._

/** Row-wise masked int8 softmax with Q0.7 output.
  *
  * A true mask includes a sample. Excluded samples do not affect the maximum
  * or denominator and produce zero. An all-masked row also produces all zeros.
  */
class MaskedSoftmax(elements: Int = 4, dataWidth: Int = 8, accWidth: Int = 32)
    extends Component {
  require(elements >= 1 && dataWidth == 8 && accWidth >= 24)
  private val indexWidth = math.max(1, log2Up(elements))

  val io = new Bundle {
    val inputValid = in Bool ()
    val inputReady = out Bool ()
    val inputData = in SInt (dataWidth bits)
    val inputMask = in Bool ()
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputData = out SInt (dataWidth bits)
  }

  private val exponentTable = Vec(SoftmaxTables.exponentQ15.map(value => U(value, 16 bits)))
  object State extends SpinalEnum { val load, sum, output = newElement() }
  private val state = Reg(State()) init State.load
  private val values = Vec(Reg(SInt(dataWidth bits)), elements)
  private val masks = Vec(Reg(Bool()), elements)
  private val index = Reg(UInt(indexWidth bits)) init 0
  private val rowMaximum = Reg(SInt(dataWidth bits)) init 0
  private val anyEnabled = Reg(Bool()) init False
  private val exponentSum = Reg(UInt(accWidth bits)) init 0

  private val difference = (rowMaximum - values(index)).asUInt.resize(8)
  private val exponent = Mux(masks(index), exponentTable(difference), U(0, 16 bits))
  private val sumNext = (exponentSum + exponent).resize(accWidth)
  private val quotient = UInt(accWidth bits)
  quotient := 0
  when(exponentSum =/= 0) {
    quotient := ((exponent.resize(accWidth) * 128 + exponentSum / 2) / exponentSum).resize(accWidth)
  }

  io.inputReady := state === State.load
  io.outputValid := state === State.output
  io.outputData := 0
  when(masks(index) && anyEnabled) {
    io.outputData := Mux(quotient > 127, S(127, dataWidth bits), quotient.resize(dataWidth).asSInt)
  }

  switch(state) {
    is(State.load) {
      when(io.inputValid) {
        values(index) := io.inputData
        masks(index) := io.inputMask
        when(io.inputMask && (!anyEnabled || io.inputData > rowMaximum)) {
          rowMaximum := io.inputData
        }
        when(io.inputMask) { anyEnabled := True }
        when(index === elements - 1) {
          index := 0
          exponentSum := 0
          state := State.sum
        }.otherwise { index := index + 1 }
      }
    }
    is(State.sum) {
      exponentSum := sumNext
      when(index === elements - 1) {
        index := 0
        state := State.output
      }.otherwise { index := index + 1 }
    }
    is(State.output) {
      when(io.outputReady) {
        when(index === elements - 1) {
          index := 0
          rowMaximum := 0
          anyEnabled := False
          exponentSum := 0
          state := State.load
        }.otherwise { index := index + 1 }
      }
    }
  }
}
