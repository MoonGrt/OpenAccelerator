package operators.norm

import chisel3._
import chisel3.util._

/** Row-wise masked int8 softmax with Q0.7 output.
  *
  * A true mask includes a sample. Excluded samples do not affect the maximum
  * or denominator and produce zero. An all-masked row also produces all zeros.
  */
class MaskedSoftmax(elements: Int = 4, dataWidth: Int = 8, accWidth: Int = 32) extends Module {
  require(elements >= 1 && dataWidth == 8 && accWidth >= 24)
  private val indexWidth = math.max(1, log2Ceil(elements))

  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val inputReady = Output(Bool())
    val inputData = Input(SInt(dataWidth.W))
    val inputMask = Input(Bool())
    val outputValid = Output(Bool())
    val outputReady = Input(Bool())
    val outputData = Output(SInt(dataWidth.W))
  })

  private val exponentTable = VecInit(SoftmaxTables.exponentQ15.map(_.U(16.W)))
  private val sLoad :: sSum :: sOutput :: Nil = Enum(3)
  private val state = RegInit(sLoad)
  private val values = Reg(Vec(elements, SInt(dataWidth.W)))
  private val masks = Reg(Vec(elements, Bool()))
  private val index = RegInit(0.U(indexWidth.W))
  private val rowMaximum = RegInit(0.S(dataWidth.W))
  private val anyEnabled = RegInit(false.B)
  private val exponentSum = RegInit(0.U(accWidth.W))

  private val difference = (rowMaximum - values(index)).asUInt
  private val exponent = Mux(masks(index), exponentTable(difference), 0.U)
  private val sumNext = exponentSum + exponent
  private val quotient = Mux(
    exponentSum === 0.U,
    0.U,
    (exponent * 128.U + exponentSum / 2.U) / exponentSum
  )

  io.inputReady := state === sLoad
  io.outputValid := state === sOutput
  io.outputData := Mux(
    !masks(index) || !anyEnabled,
    0.S,
    Mux(quotient > 127.U, 127.S, quotient(7, 0).asSInt)
  )

  switch(state) {
    is(sLoad) {
      when(io.inputValid) {
        values(index) := io.inputData
        masks(index) := io.inputMask
        when(io.inputMask && (!anyEnabled || io.inputData > rowMaximum)) {
          rowMaximum := io.inputData
        }
        when(io.inputMask) { anyEnabled := true.B }
        when(index === (elements - 1).U) {
          index := 0.U
          exponentSum := 0.U
          state := sSum
        }.otherwise { index := index + 1.U }
      }
    }
    is(sSum) {
      exponentSum := sumNext
      when(index === (elements - 1).U) {
        index := 0.U
        state := sOutput
      }.otherwise { index := index + 1.U }
    }
    is(sOutput) {
      when(io.outputReady) {
        when(index === (elements - 1).U) {
          index := 0.U
          rowMaximum := 0.S
          anyEnabled := false.B
          exponentSum := 0.U
          state := sLoad
        }.otherwise { index := index + 1.U }
      }
    }
  }
}
