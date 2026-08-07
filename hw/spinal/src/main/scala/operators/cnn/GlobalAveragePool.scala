package operators.cnn

import spinal.core._

/** Fixed-element signed-int8 global average pooling stream. */
class NNGlobalAveragePool(elements: Int = 4) extends Component {
  require(elements >= 1)
  private val countWidth = math.max(1, log2Up(elements))
  val io = new Bundle {
    val inputValid = in Bool()
    val inputReady = out Bool()
    val inputData = in SInt(8 bits)
    val outputValid = out Bool()
    val outputReady = in Bool()
    val outputData = out SInt(8 bits)
  }

  val count = Reg(UInt(countWidth bits)) init(0)
  val accumulator = Reg(SInt(32 bits)) init(0)
  val outputValid = Reg(Bool()) init(False)
  val outputData = Reg(SInt(8 bits)) init(0)
  val sumNext = (accumulator + io.inputData.resize(32)).resize(32)
  io.inputReady := !outputValid
  io.outputValid := outputValid
  io.outputData := outputData

  when(outputValid && io.outputReady) { outputValid := False }
  when(io.inputValid && io.inputReady) {
    when(count === elements - 1) {
      count := 0
      accumulator := 0
      outputData := (sumNext / elements).resize(8)
      outputValid := True
    } otherwise {
      count := count + 1
      accumulator := sumNext
    }
  }
}
