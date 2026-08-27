package operators.norm

import spinal.core._

/** Row-wise int8 softmax with Q0.15 exponent ROM and Q0.7 output. */
class Softmax(elements: Int = 4, dataWidth: Int = 8, accWidth: Int = 32) extends Component {
  require(elements >= 1 && dataWidth == 8 && accWidth >= 24)
  private val indexWidth = math.max(1, log2Up(elements))
  val io = new Bundle {
    val inputValid = in Bool (); val inputReady = out Bool ();
    val inputData = in SInt (dataWidth bits)
    val outputValid = out Bool (); val outputReady = in Bool ();
    val outputData = out SInt (dataWidth bits)
  }
  private val exponentTable = Vec(
    Seq(32767, 30782, 28917, 27165, 25519, 23973, 22520, 21156, 19874, 18670, 17539, 16476, 15478,
      14540, 13659, 12832, 12054, 11324, 10638, 9993, 9388, 8819, 8285, 7783, 7311, 6868, 6452,
      6061, 5694, 5349, 5025, 4721, 4435, 4166, 3913, 3676, 3454, 3244, 3048, 2863, 2690, 2527,
      2374, 2230, 2095, 1968, 1849, 1737, 1631, 1533, 1440, 1352, 1271, 1194, 1121, 1053, 989, 930,
      873, 820, 771, 724, 680, 639, 600, 564, 530, 498, 467, 439, 412, 387, 364, 342, 321, 302, 283,
      266, 250, 235, 221, 207, 195, 183, 172, 162, 152, 143, 134, 126, 118, 111, 104, 98, 92, 86,
      81, 76, 72, 67, 63, 59, 56, 52, 49, 46, 43, 41, 38, 36, 34, 32, 30, 28, 26, 25, 23, 22, 21,
      19, 18, 17, 16, 15, 14, 13, 12, 12, 11, 10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4,
      4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).map(value => U(value, 16 bits))
  )
  object State extends SpinalEnum { val load, sum, output = newElement() }
  val state = Reg(State()) init (State.load)
  val values = Vec(Reg(SInt(dataWidth bits)), elements)
  val index = Reg(UInt(indexWidth bits)) init 0
  val rowMaximum = Reg(SInt(dataWidth bits)) init 0
  val exponentSum = Reg(UInt(accWidth bits)) init 0
  val difference = (rowMaximum - values(index)).asUInt.resize(8)
  val exponent = exponentTable(difference)
  val sumNext = (exponentSum + exponent).resize(accWidth)
  val quotient =
    ((exponent.resize(accWidth) * 128 + exponentSum / 2) / exponentSum).resize(accWidth)
  io.inputReady := state === State.load
  io.outputValid := state === State.output
  io.outputData := Mux(quotient > 127, S(127, 8 bits), quotient.resize(8).asSInt)
  switch(state) {
    is(State.load) {
      when(io.inputValid) {
        values(index) := io.inputData
        when(index === 0 || io.inputData > rowMaximum)(rowMaximum := io.inputData)
        when(index === elements - 1) { index := 0; exponentSum := 0; state := State.sum }
          .otherwise(index := index + 1)
      }
    }
    is(State.sum) {
      exponentSum := sumNext
      when(index === elements - 1) { index := 0; state := State.output }
        .otherwise(index := index + 1)
    }
    is(State.output) {
      when(io.outputReady) {
        when(index === elements - 1) { index := 0; state := State.load }
          .otherwise(index := index + 1)
      }
    }
  }
}
