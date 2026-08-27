package operators.norm

import chisel3._
import chisel3.util._

/** Row-wise int8 softmax with Q0.15 exponent ROM and Q0.7 output. */
class Softmax(elements: Int = 4, dataWidth: Int = 8, accWidth: Int = 32) extends Module {
  require(elements >= 1 && dataWidth == 8 && accWidth >= 24)
  private val indexWidth = math.max(1, log2Ceil(elements))
  val io = IO(new Bundle {
    val inputValid = Input(Bool()); val inputReady = Output(Bool())
    val inputData = Input(SInt(dataWidth.W)); val outputValid = Output(Bool())
    val outputReady = Input(Bool()); val outputData = Output(SInt(dataWidth.W))
  })
  private val exponentTable = VecInit(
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
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).map(_.U(16.W))
  )
  val sLoad :: sSum :: sOutput :: Nil = Enum(3)
  val state = RegInit(sLoad)
  val values = Reg(Vec(elements, SInt(dataWidth.W)))
  val index = RegInit(0.U(indexWidth.W))
  val rowMaximum = RegInit(0.S(dataWidth.W))
  val exponentSum = RegInit(0.U(accWidth.W))
  val difference = (rowMaximum - values(index)).asUInt
  val exponent = exponentTable(difference)
  val sumNext = exponentSum + exponent
  val quotient = (exponent * 128.U + exponentSum / 2.U) / exponentSum
  io.inputReady := state === sLoad
  io.outputValid := state === sOutput
  io.outputData := Mux(quotient > 127.U, 127.S, quotient(7, 0).asSInt)
  switch(state) {
    is(sLoad) {
      when(io.inputValid) {
        values(index) := io.inputData
        when(index === 0.U || io.inputData > rowMaximum)(rowMaximum := io.inputData)
        when(index === (elements - 1).U) { index := 0.U; exponentSum := 0.U; state := sSum }
          .otherwise(index := index + 1.U)
      }
    }
    is(sSum) {
      exponentSum := sumNext
      when(index === (elements - 1).U) { index := 0.U; state := sOutput }
        .otherwise(index := index + 1.U)
    }
    is(sOutput) {
      when(io.outputReady) {
        when(index === (elements - 1).U) { index := 0.U; state := sLoad }
          .otherwise(index := index + 1.U)
      }
    }
  }
}
